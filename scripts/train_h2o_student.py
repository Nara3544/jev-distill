"""H2O-Lightning-4B（手元の MLX 8bit）を生徒にして、LoRA で蒸留する。画像の読み取りを保つ。.venv-h2o で動かす。

教材（すべて手元にあるもの。ダウンロードしない）:
  teacher … data/train.jsonl の SII 教師分布 `target`（Qwen3.8-27B 由来。Jev / Gemini Decision の出力ではない）と正解 `gold`
  replay  … data/train.jsonl から別に取った問いに、元の H2O 自身の確率（ref）を付けたもの。元の振る舞いから離れすぎないための錨
  image   … data/screens-v3/train.jsonl（画像の対照ペア、正解は作り方から決まる）。正解と元の H2O の確率（ref）の両方に合わせる
  dev     … train.jsonl の取り置き（教師分布つき）、screens-v3/dev.jsonl（族を分けて生成）、日本語の業務判断 dev
            （data/dev-ja/dev_ja.jsonl、自作）。best を選ぶのに使う。
            評価（scripts/eval_h2o_student.py）の val / val_kl / jeval / screens/eval は学習にも best 選びにも使わない。

損失（1問ずつ。配られる確率 softmax(z/T) に対して）:
  teacher: KL(target || p) + gold_ce * CE(gold)
  replay : ref_w * KL(ref || p)
  image  : img_gold * CE(gold) + img_ref * KL(ref || p)

保存（再開できる）: runs/h2o-student/<name>/
  ckpt/  … adapters, optimizer, progress.json（--save-every ごと）。--resume で続きから
  best/  … dev の同じ行で 8bit の基準と比べ、どの区分の正答率もペア正答率も下がらない候補の中で、
           教師 KL ＋ 画像 NLL が最小のもの（条件を満たす候補がなければ作らない）
  fingerprint.json … 基準モデル・読み出し条件・教材の中身の指紋。--resume で違えば再開を拒否
  final/ … 最後のステップ
  （元の H2O の確率は runs/h2o-student/_ref_cache_v2/ に、基準モデルと各問の中身の指紋で置き、実行をまたいで使い回す）
ログ: logs/h2o-<name>.jsonl
models/ と vendor/ には何も書かない。

例:
  .venv-h2o/bin/python scripts/train_h2o_student.py --name smoke --steps 4 --grad-accum 2 --replay-n 4 --dev-text-n 4 --dev-image-pairs 2 --eval-every 4
  .venv-h2o/bin/python scripts/train_h2o_student.py --name s1 --steps 1500          # 本番（長時間。了承を得てから）
  .venv-h2o/bin/python scripts/train_h2o_student.py --name s1 --steps 1500 --resume # 中断したら続きから
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.dont_write_bytecode = True


def read_jsonl(path):
    return [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]


def parse_mix(s):
    out = {}
    for part in s.split(","):
        k, v = part.split("=")
        out[k.strip()] = float(v)
    tot = sum(out.values())
    return {k: v / tot for k, v in out.items() if v > 0}


FINGERPRINT_EXCLUDE_ARGS = (
    "eval_every",
    "save_every",
    "steps",
    "vision_cache",
    "vision_cache_mib",
    "cache_reference",
    "max_footprint_gb",
    "mlx_cache_gb",
    "grad_checkpoint_skip_text_tokens",
    "dev_vision_cache",
    "cache_labels",
    "vision_disk_cache",
    "vision_disk_cache_scope",
    "vision_disk_cache_mib",
    "vision_disk_cache_count",
    "fast_delta",
    "text_batch_size",
    "text_batch_max_tokens",
    "text_batch_max_padded_tokens",
    "text_batch_max_pad_ratio",
)


class StepTimer:
    """学習ステップだけの経過時間から s_per_step を計算し、dev 評価や ckpt 保存時間を混ぜない。"""

    def __init__(self, start_step: int = 0):
        self.train_s = 0.0
        self.save_s = 0.0
        self.steps = 0
        self.last_step = start_step

    def add_train(self, dt: float) -> None:
        self.train_s += float(dt)
        self.steps += 1

    def add_save(self, dt: float) -> None:
        self.save_s += float(dt)

    def flush(self, step: int) -> dict:
        n = self.steps if self.steps > 0 else max(step - self.last_step, 1)
        out = {
            "s_per_step": round(self.train_s / n, 2),
            "interval_steps": n,
            "train_s": round(self.train_s, 2),
            "save_s": round(self.save_s, 2),
        }
        self.train_s = 0.0
        self.save_s = 0.0
        self.steps = 0
        self.last_step = step
        return out


def build_fingerprint(model_fp: str, data_fp: dict, lora_config: dict | None, run_cfg: dict) -> dict:
    """再開互換を保つ指紋 dict を組み立てる（実行時だけの最適化・キャッシュ指定は除外）。"""
    return {
        "model": model_fp,
        "data": data_fp,
        "lora": lora_config,
        "train_args": {k: v for k, v in run_cfg.items() if k not in FINGERPRINT_EXCLUDE_ARGS},
    }


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--name", required=True)
    ap.add_argument("--model", default=os.path.join(ROOT, "models", "h2o-lightning-4b-8bit"))
    ap.add_argument("--train", default=os.path.join(ROOT, "data", "v2", "train.jsonl"),
                    help="族単位で分け直した教材（#4）。旧 data/train.jsonl は使わない")
    ap.add_argument("--screens", default=os.path.join(ROOT, "data", "screens-v3", "train.jsonl"),
                    help="画像の学習ペア（v3: タイトルバーを除いた画面内容の族を eval / dev と分けて生成）")
    ap.add_argument("--screens-dev", default=os.path.join(ROOT, "data", "screens-v3", "dev.jsonl"),
                    help="画像の dev（best 選び）。空文字なら --screens から --dev-image-pairs 組を取り置く（旧方式）")
    ap.add_argument("--screens-holdout", default=os.path.join(ROOT, "data", "screens-v3", "eval.jsonl"),
                    help="画像の評価セット。族の鍵か画像が重なる dev / 学習のペアを外す（学習には使わない）")
    ap.add_argument("--holdout", default=",".join(os.path.join(ROOT, "data", "v2", f) for f in ("val.jsonl", "val_kl.jsonl")),
                    help="学習にも dev にも使わない行のファイル（カンマ区切り）。族でつながる行も外す")
    ap.add_argument("--dev-ja", default=os.path.join(ROOT, "data", "dev-ja", "dev_ja.jsonl"),
                    help="日本語の業務判断の dev（自作。評価セット＝日本語15問・JEVal などとは別）。best 選びで日本語の区分を必須にする。"
                         "空文字で使わない（そのときは best は保留）")
    ap.add_argument("--ja-eval", default=os.path.join(ROOT, "data", "v2", "jeval.jsonl"),
                    help="--dev-ja と族が重ならないことを確かめる評価セット（カンマ区切り）。重なれば止める")
    ap.add_argument("--best-tol", type=float, default=0.0, help="best の条件: dev の各区分の正答率・ペア正答率が基準からこれ以上下がらない")
    ap.add_argument("--sources", default=None, help="teacher に使う元データ（カンマ区切り）。省略で全部。"
                    "基準評価で SII 教師が H2O より強い元データだけに絞るのに使う")
    ap.add_argument("--licenses", default=os.path.join(ROOT, "licenses.json"),
                    help="元データの許諾の表。--allow-tiers に無い tier の元データは teacher / replay / dev のすべてから外す")
    ap.add_argument("--allow-tiers", default="ok")
    ap.add_argument("--teacher-filter", choices=("agree", "none"), default="agree",
                    help="agree: 確定した正解と教師の最上位が食い違う・同率の teacher 行を保留する（#11。train の行だけで判断）")
    ap.add_argument("--soft-margin", type=float, default=0.7, help="軟ラベルの正解を『はっきり』とみなす最上位の割合")
    ap.add_argument("--mix", default="teacher=0.6,replay=0.2,image=0.2")
    ap.add_argument("--steps", type=int, default=1500, help="最適化の回数（1回 = grad-accum 問）")
    ap.add_argument("--grad-accum", type=int, default=8)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--warmup", type=int, default=50)
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--scale", type=float, default=2.0)
    ap.add_argument("--lora-layers", default=None, help="LoRA を入れる層（例 '16-31'）。省略で全32層")
    ap.add_argument("--max-tokens", type=int, default=1024, help="これより長い文字の問いは学習に使わない")
    ap.add_argument("--max-image-tokens", type=int, default=1700,
                    help="これより長い画像の問いは学習に使わない（screens-v3 は 466〜1,664。1024 にすると学習の画像の 4 割が抜ける）")
    ap.add_argument("--no-grad-checkpoint", dest="grad_checkpoint", action="store_false",
                    help="層ごとの再計算を切る（既定は入れる。長い問いで 24GB を超えないため。損失と勾配は同じ）")
    ap.add_argument("--grad-checkpoint-skip-text-tokens", type=int, default=0,
                    help="文字だけの問いで n_tokens <= N なら層ごとの再計算を省く（0 で無効＝既定。画像と長文は常に再計算。例: 153）")
    ap.add_argument("--max-footprint-gb", type=float, default=20.0,
                    help="ログのたびに、その区間のプロセスの phys_footprint 最大がこれを超えたら ckpt を保存して止める（swap の前に止める）")
    ap.add_argument("--mlx-cache-gb", type=float, default=2.0, help="MLX の再利用用のバッファの上限（GB）。段階の切り替えで解放する")
    ap.add_argument("--gold-ce", type=float, default=0.1)
    ap.add_argument("--ref-w", type=float, default=1.0)
    ap.add_argument("--img-gold", type=float, default=1.0)
    ap.add_argument("--img-ref", type=float, default=0.5)
    ap.add_argument("--replay-n", type=int, default=1500)
    ap.add_argument("--image-n", type=int, default=0, help="画像の教材の数の上限（0 で全部。短い試験用）")
    ap.add_argument("--teacher-n", type=int, default=0, help="teacher の教材の数の上限（0 で全部。短い試験用）")
    ap.add_argument("--dev-text-n", type=int, default=200)
    ap.add_argument("--dev-image-pairs", type=int, default=40)
    ap.add_argument("--eval-every", type=int, default=100)
    ap.add_argument("--save-every", type=int, default=50)
    ap.add_argument("--clip", type=float, default=1.0)
    ap.add_argument("--vision-cache-mib", type=int, default=256)
    ap.add_argument("--cache-reference", action="store_true")
    ap.add_argument("--vision-cache", type=int, default=256, help="画像の塔の出力を覚えておく枚数")
    ap.add_argument("--dev-vision-cache", action="store_true",
                    help="dev_eval() の画像評価で凍結画像の塔の出力を再利用する（既定はオフ）")
    ap.add_argument("--cache-labels", action="store_true",
                    help="推論評価（dev_eval）で選択肢ラベル行の復号結果を使い回す（既定はオフ）")
    ap.add_argument("--vision-disk-cache", default="",
                    help="凍結画像特徴をディスク（safetensors）へ保存・再利用するディレクトリ（空文字で無効＝既定）")
    ap.add_argument("--vision-disk-cache-scope", choices=("dev", "all"), default="dev",
                    help="ディスクキャッシュを使う範囲: dev は dev_eval() のみ（既定）、all は学習中の画像にも使う")
    ap.add_argument("--vision-disk-cache-mib", type=int, default=1024,
                    help="ディスクキャッシュの容量上限（MiB、0 で無効）")
    ap.add_argument("--vision-disk-cache-count", type=int, default=2048,
                    help="ディスクキャッシュの最大ファイル数（0 で無効）")
    ap.add_argument("--fast-delta", action="store_true", help="学習用DeltaNetのブロック逆行列と専用の逆伝播を使う")
    ap.add_argument("--text-batch-size", type=int, default=1,
                    help="短文マイクロバッチの最大件数（1 で無効＝既定。2 以上でステップ内の短文だけまとめる）")
    ap.add_argument("--text-batch-max-tokens", type=int, default=256,
                    help="マイクロバッチ対象にする文字問の最大トークン数（画像とこれより長い文字問は常に逐次）")
    ap.add_argument("--text-batch-max-padded-tokens", type=int, default=1024,
                    help="1 マイクロバッチのパディング後総トークン数 (B * S_pad) の上限（0 で無制限）")
    ap.add_argument("--text-batch-max-pad-ratio", type=float, default=1.5,
                    help="1 マイクロバッチの (B * S_pad) / 実トークン総数 の上限（0.0 で無制限）")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--resume", action="store_true")
    return ap


def main():
    ap = build_parser()
    a = ap.parse_args()
    if a.grad_checkpoint_skip_text_tokens < 0:
        ap.error("--grad-checkpoint-skip-text-tokens は 0 以上")
    if a.vision_disk_cache_mib < 0 or a.vision_disk_cache_count < 0:
        ap.error("--vision-disk-cache-mib と --vision-disk-cache-count は 0 以上")

    from jevdistill.text_batch import TextBatchConfig, TextBatchRunner, pack_short_text_batches

    try:
        tb_cfg = TextBatchConfig(
            batch_size=a.text_batch_size,
            max_tokens=a.text_batch_max_tokens,
            max_padded_tokens=a.text_batch_max_padded_tokens,
            max_pad_ratio=a.text_batch_max_pad_ratio,
        )
    except ValueError as exc:
        ap.error(str(exc))

    import mlx.core as mx
    import mlx.nn as nn

    mx.set_cache_limit(int(a.mlx_cache_gb * (1 << 30)))
    import mlx.optimizers as optim
    from mlx.utils import tree_flatten, tree_map, tree_unflatten

    from jevdistill import h2o_eval
    from jevdistill.h2o_prompt import permute, row_to_question
    from jevdistill.h2o_student import LORA_KEYS_DEFAULT, H2OStudent, distill_loss
    from jevdistill.memory import FootprintMeter
    from jevdistill.train_guard import NonFiniteGuard

    out_dir = os.path.join(ROOT, "runs", "h2o-student", a.name)
    ckpt = os.path.join(out_dir, "ckpt")
    if os.path.exists(os.path.join(ckpt, "progress.json")) and not a.resume:
        sys.exit(f"{ckpt} に途中の保存がある。続けるなら --resume、やり直すなら別の --name")
    os.makedirs(out_dir, exist_ok=True)
    log_path = os.path.join(ROOT, "logs", f"h2o-{a.name}.jsonl")
    os.makedirs(os.path.dirname(log_path), exist_ok=True)
    run_cfg = {k: v for k, v in vars(a).items() if k != "resume"}
    if not a.resume:
        json.dump(run_cfg, open(os.path.join(out_dir, "run_config.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)

    def log(**kw):
        kw["t"] = time.strftime("%Y-%m-%dT%H:%M:%S")
        with open(log_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(kw, ensure_ascii=False) + "\n")
        print(json.dumps(kw, ensure_ascii=False)[:400], flush=True)

    # ---------------------------------------------------------------- 教材の分け方（seed で決まる。再開しても同じ）
    # 問題族（同じ本文か同じ group_id で鎖状につながる行）ごとに分け、dev / replay / teacher をまたがせない（#4）。
    # val / val_kl（評価）と族でつながる行は、学習にも dev にも使わない。画像は対照ペアごと分ける。
    from jevdistill.grouping import split_training
    from jevdistill import h2o_select
    from jevdistill.h2o_select import data_fingerprint, file_sha256, item_fingerprint, model_fingerprint
    from jevdistill.h2o_student import resolve as resolve_path

    rows = read_jsonl(a.train)
    # 許諾（licenses.json の tier）が allow に無い元データ・表に無い元データは、どの用途にも使わない（fail closed）
    lic = json.load(open(a.licenses, encoding="utf-8"))["sources"]
    allow = set(a.allow_tiers.split(","))
    lic_drop = {}
    for r in rows:
        if (lic.get(r.get("source")) or {}).get("tier") not in allow:
            lic_drop[str(r.get("source"))] = lic_drop.get(str(r.get("source")), 0) + 1
    rows = [r for r in rows if (lic.get(r.get("source")) or {}).get("tier") in allow]
    sources = set(a.sources.split(",")) if a.sources else None
    holdout = []
    for name in a.holdout.split(",") if a.holdout else []:
        if os.path.exists(name):
            holdout += read_jsonl(name)
    screens = read_jsonl(a.screens) if os.path.exists(a.screens) else []
    if a.screens and not screens:
        sys.exit(f"画像の学習ペアがない: {a.screens}（make_screen_pairs.py --out data/screens-v3 で作る）")
    dev_screens = None
    if a.screens_dev:
        if not os.path.exists(a.screens_dev):
            sys.exit(f"画像の dev がない: {a.screens_dev}")
        dev_screens = read_jsonl(a.screens_dev)
    hold_screens = read_jsonl(a.screens_holdout) if a.screens_holdout and os.path.exists(a.screens_holdout) else []
    if a.screens_holdout and not hold_screens:
        sys.exit(f"画像の評価セットがない: {a.screens_holdout}（学習・dev と重ならないことを確かめられない）")
    dev_ja = []
    if a.dev_ja:
        if not os.path.exists(a.dev_ja):
            sys.exit(f"--dev-ja がない: {a.dev_ja}")
        dev_ja = read_jsonl(a.dev_ja)
        # 日本語 dev は評価セットの流用でないこと（同じ本文・同じ group_id で族がつながらない）を確かめる
        from jevdistill.grouping import overlaps
        sys.path.insert(0, os.path.join(ROOT, "scripts"))
        from http_bench import JA_ITEMS
        ja15 = [{"id": f"ja15-{i}", "state": st_, "question": q_.get("instructions", "")} for i, (_t, st_, q_, _g) in enumerate(JA_ITEMS)]
        evals = ja15 + [x for f_ in (a.ja_eval.split(",") if a.ja_eval else []) if os.path.exists(f_) for x in read_jsonl(f_)]
        ov = overlaps({"dev_ja": dev_ja, "eval": evals + holdout})
        if ov:
            sys.exit(f"--dev-ja が評価セットと重なる: {ov[:3]}")
        holdout = holdout + dev_ja  # 日本語 dev と族でつながる学習の行も外す
    sp = split_training(rows, screens, dev_text_n=a.dev_text_n, replay_n=a.replay_n, dev_image_pairs=a.dev_image_pairs,
                        seed=a.seed, sources=sources, holdout=holdout,
                        image_key=lambda r: tuple(file_sha256(resolve_path(p)) for p in r["images"]),
                        dev_screens=dev_screens, holdout_screens=hold_screens)
    dev_text, replay, teacher = sp["dev_text"], sp["replay"], sp["teacher"]
    dev_image, image = sp["dev_image"], sp["image"]
    dev_text = dev_text + dev_ja
    held_stats = None
    if a.teacher_filter == "agree":
        teacher, held, held_stats = h2o_select.filter_teacher(teacher, a.soft_margin)
        with open(os.path.join(out_dir, "teacher_held.jsonl"), "w", encoding="utf-8") as f:
            for h in held:
                f.write(json.dumps(h, ensure_ascii=False) + "\n")
        json.dump(held_stats, open(os.path.join(out_dir, "teacher_filter.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
        log(kind="teacher_filter", kept=held_stats["kept"], held=held_stats["held"], reason=held_stats["reason"])
    if a.image_n:
        image = image[: a.image_n]
    if a.teacher_n:
        teacher = teacher[: a.teacher_n]
    mix = parse_mix(a.mix)
    pools = {"teacher": teacher, "replay": replay, "image": image}
    for k in list(mix):
        if not pools.get(k):
            mix.pop(k)
    if not mix:
        sys.exit("使える教材がない")
    tot = sum(mix.values())
    mix = {k: v / tot for k, v in mix.items()}
    log(kind="data", teacher=len(teacher), replay=len(replay), image=len(image), dev_text=len(dev_text),
        dev_image=len(dev_image), mix=mix, sources=sorted(sources) if sources else "all",
        dropped_holdout_family=sp["dropped_holdout"], dropped_image_dup=sp["dropped_image_dup"],
        dropped_dev_image_dup=sp["dropped_dev_image_dup"], dev_ja=len(dev_ja), license_dropped=lic_drop, screens=a.screens, screens_dev=a.screens_dev)

    # ---------------------------------------------------------------- モデル
    mx.random.seed(a.seed)
    st = H2OStudent(a.model)
    if a.fast_delta:
        from jevdistill.delta_fast import enable_fast_delta
        enable_fast_delta()
    log(kind="execution", fast_delta=a.fast_delta, text_batch_size=a.text_batch_size,
        grad_checkpoint_skip_text_tokens=a.grad_checkpoint_skip_text_tokens, guard=True)
    limits = (a.vision_cache, a.vision_cache_mib << 20)
    st.configure_cache(*(limits if a.cache_reference else (0, 0)))
    ref_meter = FootprintMeter().start()
    layers = None
    if a.lora_layers:
        lo, hi = (int(x) for x in a.lora_layers.split("-"))
        layers = list(range(lo, hi + 1))
    st.grad_checkpoint = a.grad_checkpoint
    st.grad_checkpoint_skip_text_tokens = a.grad_checkpoint_skip_text_tokens
    st.cache_labels = a.cache_labels
    if a.vision_disk_cache and a.vision_disk_cache_mib > 0 and a.vision_disk_cache_count > 0:
        st.configure_disk_cache(
            a.vision_disk_cache,
            max_bytes=a.vision_disk_cache_mib << 20,
            max_count=a.vision_disk_cache_count,
        )
        st.set_disk_cache_enabled(False)
    n_mod = st.add_lora(rank=a.rank, scale=a.scale, keys=LORA_KEYS_DEFAULT, layers=layers)
    log(kind="model", lora_modules=n_mod, trainable=st.trainable_count(), load_s=round(st.load_seconds, 1))

    # ---------------------------------------------------------------- 元の H2O の確率（ref）。LoRA の B は 0 なので、今のモデル = 元の H2O
    # 指紋（#4）: 基準モデルと読み出しの条件（重み・温度・プロンプト・画素の上限）と、教材の中身
    # （画像のバイト列・設問・選択肢の順・教師分布・正解）。id は使わない（再生成で id が同じでも中身が変わるため）。
    model_fp = model_fingerprint(a.model, st.prompt.cfg, st.max_pixels)
    data_fp = data_fingerprint({"teacher": teacher, "replay": replay, "image": image, "dev_text": dev_text,
                                "dev_image": dev_image}, resolve_path)
    fp_path = os.path.join(out_dir, "fingerprint.json")
    fp = build_fingerprint(model_fp, data_fp, st.lora_config, run_cfg)
    if a.resume and os.path.exists(os.path.join(ckpt, "progress.json")):
        old = json.load(open(fp_path, encoding="utf-8")) if os.path.exists(fp_path) else None
        if old != fp:
            diff = sorted(k for k in fp if (old or {}).get(k) != fp[k])
            sys.exit(f"再開を拒否: 指紋が保存時と違う（{diff or '指紋の保存がない'}）。データや基準が変わったので、新しい --name で始める")
    else:
        json.dump(fp, open(fp_path, "w", encoding="utf-8"), ensure_ascii=False, indent=1)

    # 元の H2O の確率は、基準モデルの指紋と各問の中身の指紋で引く（旧 _ref_cache は読まない）
    ref_dir = os.path.join(ROOT, "runs", "h2o-student", "_ref_cache_v2")
    os.makedirs(ref_dir, exist_ok=True)
    ref_path = os.path.join(ref_dir, f"{model_fp[:16]}.jsonl")
    item_fp = {}

    def ifp(r):
        if r["id"] not in item_fp:
            item_fp[r["id"]] = item_fingerprint(r, resolve_path)
        return item_fp[r["id"]]

    def limit_for(r):
        return a.max_image_tokens if r.get("images") else a.max_tokens

    ref_by_fp, too_long = {}, {}
    if os.path.exists(ref_path):
        for r in read_jsonl(ref_path):
            if r.get("model") != model_fp:
                continue
            if "ref" in r:
                ref_by_fp[r["item"]] = r["ref"]
            else:
                too_long[r["item"]] = r["n_tokens"]  # 長すぎて参照を作らなかった問（学習でも使わない）
    need = [r for r in replay + image
            if ifp(r) not in ref_by_fp and not (ifp(r) in too_long and too_long[ifp(r)] > limit_for(r))]
    if need:
        if a.resume and os.path.exists(os.path.join(ckpt, "progress.json")):
            sys.exit("再開なのに参照の確率が足りない（LoRA が学習済みなので元の H2O の確率を作り直せない）。新しい --name で始める")
        st.model.eval()
        t0 = time.time()
        with open(ref_path, "a", encoding="utf-8") as f:
            for i, r in enumerate(need):
                prep = st.prepare(r)
                if prep["n_tokens"] > limit_for(r):
                    too_long[ifp(r)] = prep["n_tokens"]
                    f.write(json.dumps({"model": model_fp, "item": ifp(r), "n_tokens": prep["n_tokens"]}) + "\n")
                    continue
                p = st.predict(prep, use_vision_cache=True)  # shim の順
                ref_by_fp[ifp(r)] = p
                f.write(json.dumps({"model": model_fp, "item": ifp(r), "ref": p}) + "\n")
                f.flush()
                if (i + 1) % 200 == 0:
                    log(kind="ref", done=i + 1, total=len(need), s=round(time.time() - t0))
        log(kind="ref", done=len(need), s=round(time.time() - t0))
    ref = {r["id"]: ref_by_fp[ifp(r)] for r in replay + image if ifp(r) in ref_by_fp}

    log(kind="reference_memory", cache=st._vision_cache.stats(), memory=ref_meter.stop())
    st.configure_cache(*limits)
    st.set_disk_cache_enabled(a.vision_disk_cache_scope == "all")
    mx.clear_cache()  # 参照づくり → 学習の切り替えで、再利用用のバッファを返す

    def with_ref(r):
        """ref は shim の順で持っている。prepare は row の順 → shim の順に並べ替えるので、row の順に戻して渡す。"""
        if r["id"] not in ref:
            return None
        if "q" in r:
            return dict(r, ref=ref[r["id"]])
        _q, perm = row_to_question(r)
        back = [0.0] * len(perm)
        for i, j in enumerate(perm):
            back[j] = ref[r["id"]][i]
        return dict(r, ref=back)

    # ---------------------------------------------------------------- dev 評価
    def dev_eval():
        """dev の行ごとの正誤（区分: text / text_ja / image）とペア正誤、教師 KL・画像 NLL（h2o_select.dev_metrics）。"""
        st.model.eval()
        t0 = time.perf_counter()
        mx.clear_cache()
        prev_disk = st._disk_cache_active()
        if a.dev_vision_cache and st._vision_disk_cache is not None:
            st.set_disk_cache_enabled(True)
        try:
            recs = h2o_eval.run(st, dev_text, max_tokens=a.max_tokens) + h2o_eval.run(
                st, dev_image, max_tokens=None, repeat_cache=a.dev_vision_cache
            )
        finally:
            st.set_disk_cache_enabled(prev_disk)
            mx.clear_cache()  # dev → 学習の切り替え
            st.model.train()
        m = h2o_select.dev_metrics(recs)
        m["seconds"] = round(time.perf_counter() - t0, 2)
        return m

    def log_dev(step, d, **extra):
        kw = dict(extra)
        kw["seconds"] = d["seconds"]
        if a.dev_vision_cache:
            kw["vision_cache"] = st._vision_cache.stats()
            if st._vision_disk_cache is not None:
                kw["disk_cache"] = st._vision_disk_cache.stats()
        log(kind="dev", step=step, **h2o_select.brief(d), **kw)

    # ---------------------------------------------------------------- 最適化
    sched = optim.join_schedules([optim.linear_schedule(1e-7, a.lr, max(1, a.warmup)),
                                  optim.cosine_decay(a.lr, max(1, a.steps - a.warmup), a.lr * 0.1)], [max(1, a.warmup)])
    opt = optim.AdamW(learning_rate=sched, weight_decay=0.0)
    step0, best, base_dev = 0, None, None
    if a.resume and os.path.exists(os.path.join(ckpt, "progress.json")):
        prog = json.load(open(os.path.join(ckpt, "progress.json"), encoding="utf-8"))
        st.model.load_weights(os.path.join(ckpt, "adapters.safetensors"), strict=False)
        opt.init(st.model.trainable_parameters())
        opt.state = tree_unflatten(list(mx.load(os.path.join(ckpt, "optimizer.safetensors")).items()))
        step0, best, base_dev = prog["step"], prog.get("best"), prog.get("base_dev")
        log(kind="resume", step=step0, best=best)
    if base_dev is None:
        base_dev = dev_eval()
        log_dev(0, base_dev, base=True)
        missing = h2o_select.missing_required(base_dev)
        if missing:
            log(kind="warn", msg=f"dev に必須区分がない: {missing}。best は出さず保留（日本語の文字は --dev-ja で渡す）")

    st.model.train()
    holder = {}

    def loss_fn():
        p = holder["prep"]
        z = st.label_logits(p, use_vision_cache=True)
        return distill_loss(z, p, **holder["w"])[0]

    vg = nn.value_and_grad(st.model, loss_fn)
    tb_runner = TextBatchRunner(st, tb_cfg) if tb_cfg.enabled else None
    weights = {"teacher": {"w_teacher": 1.0, "w_gold": a.gold_ce, "w_ref": 0.0},
               "replay": {"w_teacher": 0.0, "w_gold": 0.0, "w_ref": a.ref_w},
               "image": {"w_teacher": 0.0, "w_gold": a.img_gold, "w_ref": a.img_ref}}

    # 取り出し順は seed とステップから決める（再開しても同じ並び）
    kinds, probs = list(mix), [mix[k] for k in mix]
    order = {k: list(range(len(pools[k]))) for k in kinds}
    for k in kinds:
        random.Random(f"{a.seed}-{k}").shuffle(order[k])

    def draw(step, j):
        r = random.Random(f"{a.seed}-{step}-{j}")
        k = r.choices(kinds, probs)[0]
        idx = r.randrange(len(pools[k]))
        return k, pools[k][order[k][idx]]

    def save(dirname, step, extra=None):
        # 書く前に重み（ckpt は optimizer 状態も）が有限か確かめる。異常なら何も書かずに止める（#19）
        guard.check_save(dirname, step, st.model.trainable_parameters(), opt.state if dirname == "ckpt" else None)
        d = os.path.join(out_dir, dirname)
        st.save_adapters(d, {"step": step, "run_config": run_cfg, **(extra or {})})
        if dirname == "ckpt":
            mx.save_safetensors(os.path.join(d, "optimizer.safetensors"), dict(tree_flatten(opt.state)))
            json.dump({"step": step, "best": best, "base_dev": base_dev}, open(os.path.join(d, "progress.json"), "w"), indent=1)
        guard.mark_saved(dirname, step)

    # 非有限の検査（#19）。異常なら最後の正常な保存に触らず、原因を記録して終了コード 4 で止める
    guard = NonFiniteGuard(log=log, record_path=os.path.join(out_dir, "nonfinite_stop.json"),
                           last_saved={"ckpt": step0} if step0 else None)

    meter = FootprintMeter().start()
    timer = StepTimer(step0)
    acc_loss, acc_n, acc_tok, by_kind, ckpt_skipped = 0.0, 0, 0, {}, 0
    skipped_long = {}
    for step in range(step0 + 1, a.steps + 1):
        t_step0 = time.perf_counter()
        guard.begin_step(step)
        grads, n = None, 0
        j = 0
        short_texts = []
        short_rows = {}

        def run_single(kind, prep, row=None):
            nonlocal grads, acc_loss, acc_n, acc_tok, ckpt_skipped
            if a.grad_checkpoint and not st.should_grad_checkpoint(prep):
                ckpt_skipped += 1
            # 凍結した画像塔は勾配計算の外で実行し、各画像の特徴を明示的に渡す。
            if prep.get("pixel_values") is not None:
                prep["frozen_image_features"] = st._image_features(prep)
            holder["prep"], holder["w"] = prep, weights[kind]
            loss, g = vg()
            g_ok = guard.flag(g)  # 勾配の有限フラグ（損失と同じ eval で確定。損失は有限でも勾配だけ NaN の場合を拾う）
            mx.eval(loss, g, g_ok)
            lv = float(loss.item())
            guard.check_micro(step, kind, row, lv, g_ok, g)
            grads = g if grads is None else tree_map(lambda x, y: x + y, grads, g)
            mx.eval(grads)  # 足し算をその場で確定し、前の問いの勾配と計算グラフを持ち越さない
            del g
            acc_loss += lv
            acc_n += 1
            acc_tok += prep["n_tokens"]
            by_kind.setdefault(kind, []).append(lv)

        while n < a.grad_accum and j < a.grad_accum * 4:
            kind, row = draw(step, j)
            j += 1
            if kind in ("replay", "image"):
                row = with_ref(row)
                if row is None:
                    continue
            prep = st.prepare(row)
            if prep["n_tokens"] > limit_for(row):
                skipped_long[kind] = skipped_long.get(kind, 0) + 1
                continue
            n += 1
            if tb_runner is not None and tb_cfg.is_eligible(prep):
                short_texts.append((kind, prep))
                short_rows[id(prep)] = row
            else:
                run_single(kind, prep, row=row)
        if short_texts:
            for mb in pack_short_text_batches(short_texts, tb_cfg):
                if len(mb) == 1:
                    kind, prep = mb[0]
                    tb_runner.record_singleton(prep["n_tokens"])
                    run_single(kind, prep, row=short_rows.get(id(prep)))
                else:
                    losses, g, meta = tb_runner.value_and_grad(mb, weights, flag_fn=guard.flag)
                    guard.check_batch(
                        step,
                        [(kind, short_rows.get(id(prep))) for kind, prep in mb],
                        losses,
                        g,
                        grad_flag=meta.get("finite_ok"),
                    )
                    grads = g if grads is None else tree_map(lambda x, y: x + y, grads, g)
                    mx.eval(grads)
                    del g
                    if a.grad_checkpoint and not meta["used_checkpoint"]:
                        ckpt_skipped += len(mb)
                    for (kind, prep), lv in zip(mb, losses):
                        acc_loss += lv
                        acc_n += 1
                        acc_tok += prep["n_tokens"]
                        by_kind.setdefault(kind, []).append(lv)
        if not n:
            continue
        grads = tree_map(lambda x: x / n, grads)
        grads, gnorm = optim.clip_grad_norm(grads, a.clip)
        guard.check_step(step, acc_loss, gnorm)  # 更新の前に累積損失と勾配ノルムを見る（異常なら更新しない）
        opt.update(st.model, grads)
        upd_ok = guard.flag(st.model.trainable_parameters(), opt.state)
        mx.eval(st.model.trainable_parameters(), opt.state, upd_ok)
        guard.check_update(step, upd_ok, st.model.trainable_parameters(), opt.state)
        timer.add_train(time.perf_counter() - t_step0)
        step_logged = step % 10 == 0 or step == step0 + 1 or step == a.steps
        if step_logged:
            mem = meter.stop()
            timing = timer.flush(step)
            step_kw = {
                "step": step, "total": a.steps, "loss": acc_loss / max(acc_n, 1),
                "by_kind": {k: sum(v) / len(v) for k, v in by_kind.items()},
                "skipped_long": dict(skipped_long), "grad_norm": float(gnorm.item()),
                "lr": float(sched(opt.step).item()) if hasattr(opt, "step") else None,
                "s_per_step": timing["s_per_step"], "interval_steps": timing["interval_steps"],
                "train_s": timing["train_s"], "tokens": acc_tok,
                "cache": st._vision_cache.stats(),
                "footprint_gb": mem.get("phys_footprint_peak_gb"),
                "mlx_peak_gb": round(mx.get_peak_memory() / 1e9, 2),
            }
            if timing["save_s"] > 0:
                step_kw["save_s"] = timing["save_s"]
            if a.grad_checkpoint_skip_text_tokens > 0:
                step_kw["ckpt_skipped"] = ckpt_skipped
            if st._vision_disk_cache is not None and a.vision_disk_cache_scope == "all":
                step_kw["disk_cache"] = st._vision_disk_cache.stats()
            if tb_runner is not None:
                step_kw["text_batch"] = tb_runner.flush_stats()
            log(kind="step", **step_kw)
            fp_gb = mem.get("phys_footprint_peak_gb") or 0.0
            if fp_gb > a.max_footprint_gb:
                save("ckpt", step)
                log(kind="memory_stop", step=step, footprint_gb=fp_gb, limit_gb=a.max_footprint_gb,
                    msg="メモリが上限を超えたので ckpt を保存して止めた。原因を確かめてから --resume")
                sys.exit(3)
            acc_loss, acc_n, acc_tok, by_kind, ckpt_skipped = 0.0, 0, 0, {}, 0
        if step % a.eval_every == 0 or step == a.steps:
            # best は「8bit の基準と dev の同じ行で比べ、必須区分が揃い、どの区分の正答率もペア正答率も下がらない」候補だけ（#4）。
            # その中で教師 KL ＋ 画像 NLL の小さいものを選ぶ。評価セット（JEVal など）は使わない。
            d = dev_eval()
            ok, why = h2o_select.eligible(base_dev, d, a.best_tol)
            sc = h2o_select.score(d)
            improved = ok and (best is None or sc < best["score"])
            if improved:
                best = {"step": step, "score": sc, **h2o_select.brief(d)}
                save("best", step, {"dev": h2o_select.brief(d), "base_dev": h2o_select.brief(base_dev)})
            log_dev(step, d, eligible=ok, reasons=why, best=improved, score=sc)
        if step % a.save_every == 0 or step == a.steps:
            t_sv0 = time.perf_counter()
            save("ckpt", step)
            timer.add_save(time.perf_counter() - t_sv0)
        if step_logged:
            meter = FootprintMeter().start()
    save("final", a.steps, {"best": best, "base_dev": h2o_select.brief(base_dev)})
    if best is None:
        log(kind="warn", msg="best の条件を満たす候補がなかった（best/ は作らない）")
    log(kind="done", step=a.steps, best=best)


if __name__ == "__main__":
    main()
