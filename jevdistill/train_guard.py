"""学習の非有限（NaN / Inf）検査と、異常時に最後の正常な保存を守って止める処理（#19）。

使い方（scripts/train_h2o_student.py）:
  1. 問いごと: 勾配の有限フラグを損失・勾配と同じ mx.eval でまとめて確定し、check_micro で損失と勾配を見る
  2. 更新の前: check_step で累積損失と、clip_grad_norm の返すノルムを見る（ここで止まれば opt.update は走らない）
  3. 更新の後: 重みと optimizer 状態の有限フラグを、既存の mx.eval に相乗りさせて check_update で見る
  4. 保存の前: check_save で書き出す重み（ckpt は optimizer 状態も）を見る。異常なら何も書かずに止める

異常を見つけたら、ログ（log 関数）と record_path（既定は runs/h2o-student/<name>/nonfinite_stop.json）に
原因を書き、NonFiniteStop（SystemExit、終了コード 4）で止める。ckpt/ best/ final/ には一切触らない。

同期とメモリ: 有限フラグは各テンソルの和（float32）の有限性の積で作るので、テンソルと同じ大きさの一時配列を作らない。
和は NaN / Inf を必ず伝えるので見逃しはない。有限の値の和が float32 を溢れたときも異常とみなす（発散の兆候なので止めてよい）。
フラグの読み出しは既存の mx.eval の後なので、増える同期は 1 ステップに数個のスカラーの読み出しだけ。
"""
from __future__ import annotations

import json
import math
import os
import sys
import time

EXIT_NONFINITE = 4


class NonFiniteStop(SystemExit):
    """非有限を見つけて止めたことを表す。record に原因が入る。"""

    def __init__(self, record: dict):
        super().__init__(EXIT_NONFINITE)
        self.record = record


def _float_leaves(tree):
    import mlx.core as mx
    from mlx.utils import tree_flatten

    for k, v in tree_flatten(tree):
        if isinstance(v, mx.array) and mx.issubdtype(v.dtype, mx.floating) and v.size > 0:
            yield k, v


def _tensor_sum32(v):
    import mlx.core as mx

    return v.sum() if v.dtype == mx.float32 else v.astype(mx.float32).sum()


def finite_flag(tree):
    """tree の浮動小数の配列がすべて有限なら True になる 0 次元の bool 配列（遅延評価。呼び出し側で mx.eval する）。"""
    import mlx.core as mx

    sums = [_tensor_sum32(v) for _k, v in _float_leaves(tree)]
    if not sums:
        return mx.array(True)
    return mx.all(mx.isfinite(mx.stack(sums)))


def nonfinite_keys(tree, limit: int = 20) -> list[str]:
    """非有限の要素を含む配列の鍵（異常を見つけた後の記録用。遅いので平常時は呼ばない）。"""
    import mlx.core as mx

    out = []
    for k, v in _float_leaves(tree):
        if not bool(mx.all(mx.isfinite(v)).item()):
            out.append(k)
            if len(out) >= limit:
                break
    return out


def _flag_ok(flag) -> bool:
    if flag is None:
        return True
    if isinstance(flag, bool):
        return flag
    return bool(flag.item())


class NonFiniteGuard:
    """1 回の学習実行の非有限検査。last_saved に最後に正常に書けた保存のステップを持つ（記録用）。"""

    def __init__(self, log=None, record_path: str | None = None, last_saved: dict | None = None):
        self.log = log
        self.record_path = record_path
        self.last_saved = dict(last_saved or {})
        self.step = None
        self.micro = []  # このステップで使った問い（kind, id, loss）。止めたときの記録用

    # ------------------------------------------------------------------ 遅延フラグ
    @staticmethod
    def flag(*trees):
        return finite_flag(list(trees))

    # ------------------------------------------------------------------ 検査
    def begin_step(self, step: int) -> None:
        self.step = step
        self.micro = []

    def check_micro(self, step: int, kind: str, row: dict | None, loss_value: float, grad_flag, grads=None) -> None:
        """1 問の損失（Python の float）と勾配の有限フラグ（評価済み）を見る。"""
        rid = (row or {}).get("id")
        self.micro.append({"kind": kind, "id": rid, "loss": loss_value if math.isfinite(loss_value) else str(loss_value)})
        if not math.isfinite(loss_value):
            self._fail(step, "loss", f"step {step}: 問いの損失が有限でない（{kind} {rid}: {loss_value}）",
                       row_kind=kind, id=rid, loss=str(loss_value))
        if not _flag_ok(grad_flag):
            self._fail(step, "grad", f"step {step}: 損失は有限だが勾配が有限でない（{kind} {rid}）",
                       row_kind=kind, id=rid, loss=loss_value, keys=nonfinite_keys(grads) if grads is not None else None)

    def check_batch(self, step: int, items, losses, grads, grad_flag=None) -> None:
        """短文マイクロバッチ（jevdistill/text_batch.py の TextBatchRunner.value_and_grad）の検査。

        items: [(kind, row)]、losses: 各問いの損失（Python の float）、grads: バッチの勾配和（評価済み）。
        grad_flag を渡さなければここでフラグを作って確定する（勾配は評価済みなので、増えるのは和の計算と読み出し 1 回）。
        どの問いの損失が非有限かは問い単位で、勾配はバッチ単位で記録する。"""
        items = list(items)
        losses = [float(x) for x in losses]
        if len(items) != len(losses):
            raise ValueError(f"items と losses の数が違う（{len(items)} 対 {len(losses)}）")
        for (kind, row), lv in zip(items, losses):
            self.check_micro(step, kind, row, lv, None)
        if grad_flag is None:
            import mlx.core as mx

            grad_flag = finite_flag(grads)
            mx.eval(grad_flag)
        if not _flag_ok(grad_flag):
            ids = [(row or {}).get("id") for _k, row in items]
            self._fail(step, "grad", f"step {step}: 損失は有限だが短文バッチの勾配が有限でない（{len(items)} 問: {ids[:8]}）",
                       row_kind="text_batch", ids=ids, losses=losses, keys=nonfinite_keys(grads))

    def check_step(self, step: int, acc_loss: float, grad_norm) -> float:
        """更新の前: 累積損失と勾配ノルム（clip_grad_norm の返り値）を見る。ノルムを float で返す。"""
        if not math.isfinite(acc_loss):
            self._fail(step, "acc_loss", f"step {step}: 累積損失が有限でない（{acc_loss}）", acc_loss=str(acc_loss))
        gn = float(grad_norm.item()) if hasattr(grad_norm, "item") else float(grad_norm)
        if not math.isfinite(gn):
            self._fail(step, "grad_norm", f"step {step}: 勾配ノルムが有限でない（{gn}）", grad_norm=str(gn))
        return gn

    def check_update(self, step: int, flag, params=None, opt_state=None) -> None:
        """更新の後: 重みと optimizer 状態の有限フラグ（評価済み）を見る。"""
        if not _flag_ok(flag):
            self._fail(step, "update", f"step {step}: 更新後の重みか optimizer 状態が有限でない",
                       param_keys=nonfinite_keys(params) if params is not None else None,
                       opt_keys=nonfinite_keys(opt_state) if opt_state is not None else None)

    def check_save(self, dirname: str, step: int, params, opt_state=None) -> None:
        """保存の前: 書き出す重み（と optimizer 状態）がすべて有限か。異常なら何も書かずに止める。"""
        import mlx.core as mx

        trees = [params] if opt_state is None else [params, opt_state]
        flag = finite_flag(trees)
        mx.eval(flag)
        if not _flag_ok(flag):
            self._fail(step, "save", f"step {step}: {dirname}/ に書く重みか optimizer 状態が有限でない。保存せずに止める",
                       target=dirname, param_keys=nonfinite_keys(params),
                       opt_keys=nonfinite_keys(opt_state) if opt_state is not None else None)

    def mark_saved(self, dirname: str, step: int) -> None:
        self.last_saved[dirname] = step

    # ------------------------------------------------------------------ 停止
    def _fail(self, step: int, where: str, msg: str, **detail):
        rec = {
            "kind": "nonfinite_stop",
            "step": step,
            "where": where,
            "msg": msg + "。最後の正常な保存には触っていない。原因を確かめてから --resume",
            "last_saved": dict(self.last_saved),
            "micro": list(self.micro) if self.step == step else [],
        }
        rec.update({k: v for k, v in detail.items() if v is not None and k not in rec})
        if self.log is not None:
            try:
                self.log(**rec)
            except Exception as e:  # 記録に失敗しても止めることを優先する
                print(f"nonfinite_stop のログに失敗: {e!r}", file=sys.stderr, flush=True)
        if self.record_path:
            try:
                d = os.path.dirname(self.record_path)
                if d:
                    os.makedirs(d, exist_ok=True)
                tmp = self.record_path + ".tmp"
                with open(tmp, "w", encoding="utf-8") as f:
                    json.dump(dict(rec, t=time.strftime("%Y-%m-%dT%H:%M:%S")), f, ensure_ascii=False, indent=1)
                os.replace(tmp, self.record_path)
            except Exception as e:
                print(f"{self.record_path} の記録に失敗: {e!r}", file=sys.stderr, flush=True)
        print(rec["msg"], file=sys.stderr, flush=True)
        raise NonFiniteStop(rec)
