"""凍結した画像塔の出力を、件数と論理バイト数の上限つきで覚える LRU。mlx を import しない。

キーは2通り。どちらも「同じ入力なら同じ特徴」を保証する情報だけから作り、ファイル名や更新時刻は使わない。
  source_key … 元画像の RGB 画素・大きさ・モード、画素の上下限、processor の設定から作る。
               画面 1280x800 なら約 3 MB を読むだけで済む（processor 出力は float32 で約 25 MB）。
  image_key  … processor の出力（pixel_values と image_grid_thw）そのもの。source_key が無いときの予備。
容量は特徴配列の論理バイト数で、プロセス全体のメモリではない。
"""
import json
from collections import OrderedDict
from hashlib import sha256


def _array_bytes(arr):
    import numpy as np

    a = np.asarray(arr)
    if not a.flags.c_contiguous:
        a = np.ascontiguousarray(a)
    return repr((a.shape, str(a.dtype))).encode(), memoryview(a).cast("B")


def image_key(out, limits):
    """processor の実際の出力（順序とリサイズ後の grid を含む）から作るキー。"""
    h = sha256(b"processor-output-v1|" + repr(limits).encode())
    for name in ("pixel_values", "image_grid_thw"):
        head, body = _array_bytes(out[name])
        h.update(head)
        h.update(body)
    return h.digest()


def processor_fingerprint(processor):
    """画像の前処理を決める設定（patch・merge・正規化・リサイズ方法など）の指紋。"""
    ip = getattr(processor, "image_processor", processor)
    try:
        cfg = ip.to_dict()
    except AttributeError:
        cfg = {k: v for k, v in vars(ip).items() if not k.startswith("_")}
    body = json.dumps(cfg, sort_keys=True, default=repr, ensure_ascii=False)
    return f"{type(processor).__module__}.{type(processor).__qualname__}|{type(ip).__qualname__}|{body}"


def source_key(images, limits, fingerprint):
    """元画像（PIL、RGB に変換済み）の画素と前処理の設定から作るキー。同じ並びの同じ画素なら同じキー。"""
    h = sha256(b"source-v1|" + repr(limits).encode() + b"|" + fingerprint.encode())
    for im in images:
        h.update(repr((im.mode, im.size)).encode())
        h.update(im.tobytes())
    return h.digest()


class FeatureCache:
    def __init__(self, count, budget):
        if min(count, budget) < 0:
            raise ValueError("negative cache limit")
        self.count, self.budget = count, budget
        self.entries = OrderedDict()
        self.size = self.peak = self.hits = self.misses = self.evictions = self.oversize = 0

    @property
    def enabled(self):
        return self.count > 0 and self.budget > 0

    def get(self, key):
        # 無効のときやキーが無いときは数えない（統計が実際の参照だけを表すように）
        if key is None or not self.enabled:
            return None
        if key not in self.entries:
            self.misses += 1
            return None
        self.entries.move_to_end(key)
        self.hits += 1
        return self.entries[key]

    def put(self, key, value):
        if key is None or not self.enabled:
            return
        if key in self.entries:
            self.size -= self.entries.pop(key).nbytes
        if value.nbytes > self.budget:
            self.oversize += 1
            return
        while len(self.entries) >= self.count or self.size + value.nbytes > self.budget:
            self.size -= self.entries.popitem(last=False)[1].nbytes
            self.evictions += 1
        self.entries[key] = value
        self.size += value.nbytes
        self.peak = max(self.size, self.peak)

    def clear(self):
        self.entries.clear()
        self.size = 0

    def stats(self):
        return dict(hits=self.hits, misses=self.misses, evictions=self.evictions, oversize=self.oversize,
                    peak_bytes=self.peak, bytes=self.size, count=len(self.entries),
                    max_count=self.count, max_bytes=self.budget)
