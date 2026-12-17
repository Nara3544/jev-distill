"""H2O one-way 用、画像トークン予算のオフライン実験。通常の推論からは呼ばない。

probe_views は画像処理まで実行し、推論・入出力・キャッシュ操作はしない。
route="full" では必ず元の入力に戻す。候補の batch は計測用で、本番採用の許可ではない。
"""
from __future__ import annotations

from dataclasses import dataclass, field
from operator import index


@dataclass(frozen=True)
class ViewTrial:
    route: str
    reason: str
    max_pixels: int = 0
    vision_tokens: tuple[int, ...] = ()
    prompt_tokens: int = 0
    full_prompt_tokens: int = 0
    crop_xyxy: tuple[int, int, int, int] | None = None
    batch: object = field(default=None, repr=False, compare=False)


def _integer(value):
    if isinstance(value, bool):
        raise ValueError("bool is not an integer here")
    return index(value)


def _ids(row):
    return tuple(_integer(v) for v in (row.tolist() if hasattr(row, "tolist") else row))


def _slots(processor, text, n):
    # processor と同じ tokenizer 呼び出し。区切り・先頭・末尾・追加の説明文も含む。
    ids = _ids(processor.tokenizer([text])["input_ids"][0])
    start, pad, end = (processor.vision_start_token_id, processor.image_token_id,
                       processor.vision_end_token_id)
    if len({start, pad, end}) != 3 or any(ids.count(i) != n for i in (start, pad, end)):
        raise ValueError("unexpected image markers")
    if any(i == 0 or i + 1 == len(ids) or ids[i-1:i+2] != (start, pad, end)
           for i, token in enumerate(ids) if token == pad):
        raise ValueError("unwrapped image marker")
    return ids


def _check_batch(processor, batch, skeleton, counts):
    """総数だけでなく、各画像の grid・区切り・すべてのトークンが予測と一致するか。"""
    grid = batch["image_grid_thw"]
    if len(grid) != len(counts) or len(batch["input_ids"]) != 1:
        return False
    merge = _integer(processor.image_processor.merge_size)
    patches = 0
    for row, count in zip(grid, counts):
        t, h, w = _ids(row)
        if (t != 1 or min(h, w, merge) < 1 or h % merge or w % merge
                or h * w != count * merge**2):
            return False
        patches += h * w
    if batch["pixel_values"].shape[0] != patches:
        return False
    runs = iter(counts)
    expected = tuple(token for token in skeleton
                     for _ in range(next(runs) if token == processor.image_token_id else 1))
    return _ids(batch["input_ids"][0]) == expected


def probe_views(student, image, state, question, *, enabled=False, task="unknown",
                small_text=None, target_xyxy=None, max_visual=224, max_sequence=512,
                caps=(196608, 131072, 98304, 65536)):
    """単一の RGB 画面を、全景か全景＋同一フレームの拡大画像にする候補を試す。

    task は検証用メタデータ。単純な全景判断なら "overview"、対象範囲が確定し
    他の領域に依存しないなら "local"（左上原点の半開区間 xyxy を渡す）。
    差分だけを対象の根拠にしない。小文字の有無が不明な場合も候補にしない。
    max_sequence は次の 1 トークン込み。実際のコンテキスト上限以下に設定する。
    """
    if enabled is not True:
        return ViewTrial("full", "disabled")
    if (small_text is not False or task not in ("overview", "local")
            or not isinstance(question, dict) or question.get("type") != "choice"
            or getattr(image, "mode", None) != "RGB"):
        return ViewTrial("full", "not_eligible")

    try:
        width, height = _ids(image.size)
        budget, seq = _integer(max_visual), _integer(max_sequence)
        lo, hi = _integer(student.min_pixels), _integer(student.max_pixels)
        if min(width, height, budget, seq, lo) <= 0 or hi < lo:
            return ViewTrial("full", "invalid_limits")
        processor = student.processor
        ip = processor.image_processor
        count = ip.num_image_tokens
        sizes = [(height, width)]
        original, names, labels = student.prompt.image_prompt(state, question, 1)
        skeleton = _slots(processor, original, 1)
        full = _integer(count(height, width, min_pixels=lo, max_pixels=hi))
        if full < 1:
            return ViewTrial("full", "invalid_grid")
        full_len = len(skeleton) - 1 + full
        text, box = original, None
        if task == "local":
            x, y, right, bottom = _ids(target_xyxy)
            if not (0 <= x < right <= width and 0 <= y < bottom <= height):
                return ViewTrial("full", "invalid_region")
            # 隣接ラベルを残す余白。座標はリサイズ前のピクセルで指定する。
            x, y = max(0, x - 32), max(0, y - 32)
            right, bottom = min(width, right + 32), min(height, bottom + 32)
            box = (x, y, right, bottom)
            sizes.append((bottom - y, right - x))
            note = f"画像1は全景({width}x{height})、画像2はその一部(x1,y1,x2,y2)={box}。"
            q = dict(question, instructions=note + "\n" + question["instructions"])
            text, new_names, new_labels = student.prompt.image_prompt(state, q, 2)
            if (new_names, new_labels) != (names, labels):
                return ViewTrial("full", "changed_options")
            skeleton = _slots(processor, text, 2)
        elif target_xyxy is not None:
            return ViewTrial("full", "unexpected_region")

        # v0.7.12 の min/max は 1枚ごと、かつ全画像共通。総予算とは異なる。
        for cap in sorted({_integer(c) for c in caps}, reverse=True):
            if cap < lo or cap > hi:
                continue
            counts = tuple(_integer(count(h, w, min_pixels=lo, max_pixels=cap))
                           for h, w in sizes)
            length = len(skeleton) - len(sizes) + sum(counts)
            if (min(counts) <= 0 or sum(counts) > budget or sum(counts) >= full
                    or length + 1 > seq or length >= full_len):
                continue
            if box and counts[1] * width * height <= counts[0] * sizes[1][0] * sizes[1][1]:
                continue  # ROI の面積当たりの情報量が増えない
            images = [image, image.crop(box)] if box else [image]
            batch = processor(text=[text], images=images, return_tensors="np",
                              min_pixels=lo, max_pixels=cap)
            if not _check_batch(processor, batch, skeleton, counts):
                return ViewTrial("full", "processor_mismatch")
            return ViewTrial(task, "candidate", cap, counts, length, full_len, box, batch)
        return ViewTrial("full", "no_saving_within_budget")
    except (AttributeError, IndexError, KeyError, OverflowError, TypeError, ValueError):
        # 古い processor、未対応の入力や異なる shim 契約では高速経路を許可しない。
        return ViewTrial("full", "unsupported_input")
