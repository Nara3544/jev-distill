"""Offline only. Mimic Qwen-style resize/slots, not MLX inference or task quality."""
import math
import unittest
from types import SimpleNamespace

from jevdistill.h2o_view_budget import probe_views


class Screen:
    mode = "RGB"

    def __init__(self, width=768, height=448):
        self.size = width, height

    def crop(self, box):
        x, y, x2, y2 = box
        return Screen(x2-x, y2-y)


class FakePrompt:
    def image_prompt(self, state, q, n):
        return "[*]" * n + q["instructions"], ["left", "right"], ["A", "B"]


class FakeProcessor:
    vision_start_token_id = 1
    image_token_id = 2
    vision_end_token_id = 3
    merge_size = 2

    def __init__(self):
        self.image_processor = self
        self.calls = 0
        self.mutate = lambda batch: None

    def tokenizer(self, texts):
        return {"input_ids": [[0] + [{"[": 1, "*": 2, "]": 3}.get(x, 4)
                                     for x in text] + [5] for text in texts]}

    @staticmethod
    def _grid(h, w, low, high):
        a, b = round(h / 32), round(w / 32)
        if a * b * 1024 > high:
            scale = math.sqrt(high / (w * h))
            a, b = max(1, int(h * scale / 32)), max(1, int(w * scale / 32))
        elif a * b * 1024 < low:
            scale = math.sqrt(low / (w * h))
            a, b = math.ceil(h * scale / 32), math.ceil(w * scale / 32)
        return [1, 2 * a, 2 * b]

    def num_image_tokens(self, h, w, min_pixels, max_pixels):
        _, a, b = self._grid(h, w, min_pixels, max_pixels)
        return a * b // 4

    def __call__(self, *, text, images, min_pixels, max_pixels, return_tensors):
        self.calls += 1
        grids = [self._grid(*reversed(im.size), min_pixels, max_pixels) for im in images]
        ids, pos = [], 0
        for i in self.tokenizer(text)["input_ids"][0]:
            if i == self.image_token_id:
                _, h, w = grids[pos]
                ids.extend([i] * (h*w//4))
                pos += 1
            else:
                ids.append(i)
        patches = sum(h * w for _, h, w in grids)
        batch = {"input_ids": [ids], "image_grid_thw": grids,
                 "pixel_values": SimpleNamespace(shape=(patches, 1536))}
        self.mutate(batch)
        return batch


class TestViewBudget(unittest.TestCase):
    def setUp(self):
        self.p = FakeProcessor()
        self.s = SimpleNamespace(prompt=FakePrompt(), processor=self.p,
                                 min_pixels=65536, max_pixels=1638400)
        self.q = {"type": "choice", "instructions": "Which?"}
        self.args = dict(enabled=True, task="local", small_text=False,
                         target_xyxy=(64, 64, 256, 256))

    def trial(self, **kw):
        return probe_views(self.s, Screen(), "", self.q, **(self.args | kw))

    def test_off_and_uncertain_do_no_work(self):
        self.assertEqual(probe_views(None, None, "", {}).reason, "disabled")
        for fields in [dict(small_text=None), dict(small_text=True), dict(task="unknown"),
                       dict(target_xyxy=None), dict(target_xyxy=(1, 10, 2, 4)),
                       dict(target_xyxy=(-1, 2, 3, 4)), dict(target_xyxy=(0, 0, 769, 448)),
                       dict(target_xyxy=(0, 0, 768, 448)), dict(task="overview")]:
            with self.subTest(fields=fields):
                self.assertEqual(self.trial(**fields).route, "full")
        self.q["type"] = "box"
        self.assertEqual(self.trial().route, "full")
        self.assertEqual(self.p.calls, 0)

    def test_pixels_are_caps_not_counts(self):
        r = self.trial(task="overview", target_xyxy=None, caps=(131072,))
        self.assertEqual(r.vision_tokens, (112,))
        self.assertEqual(r.full_prompt_tokens - r.prompt_tokens, 336 - 112)
        self.assertEqual(r.prompt_tokens, len(r.batch["input_ids"][0]))

    def test_budget_includes_all_delimiters_and_crop_note(self):
        r = self.trial()
        self.assertEqual(r.route, "local")
        self.assertEqual(r.max_pixels, 131072)
        self.assertEqual(r.crop_xyxy, (32, 32, 288, 288))
        self.assertEqual(r.vision_tokens, (112, 64))
        self.assertGreater(r.prompt_tokens, sum(r.vision_tokens) + 4 + len("Which?"))
        self.assertEqual(self.q["instructions"], "Which?")
        self.assertEqual(self.p.calls, 1)
        self.assertEqual(self.trial(caps=(131072,), max_sequence=r.prompt_tokens).route, "full")
        self.assertEqual(self.trial(caps=(131072,), max_sequence=r.prompt_tokens + 1).route, "local")

    def test_min_pixels_and_grid_rounding_can_exceed_budget(self):
        # 96 x 128 before upscaling; sqrt(65536 / 12288) yields 7 x 10 notional cells.
        opts = dict(target_xyxy=(32, 32, 64, 96), caps=(131072,))
        self.assertEqual(self.trial(**opts, max_visual=112+64).route, "full")
        self.assertEqual(self.p.calls, 0)
        self.assertEqual(self.trial(**opts, max_visual=112+70).vision_tokens, (112, 70))
        self.assertEqual(self.trial(caps=(32768,)).route, "full")

    def test_no_shortcut_when_extras_erase_savings(self):
        self.s.max_pixels = 196608  # 180 image tokens vs 176 plus two-view overhead
        self.assertEqual(self.trial(caps=(131072,)).route, "full")
        self.assertEqual(self.p.calls, 0)

    def test_reject_processor_mismatch(self):
        for mutate in [lambda b: b["image_grid_thw"].reverse(),
                       lambda b: b["input_ids"][0].append(0),
                       lambda b: b["input_ids"][0].__setitem__(2, 9),
                       lambda b: b.update(pixel_values=SimpleNamespace(shape=(1,))),
                       lambda b: b["image_grid_thw"][0].__setitem__(0, 2)]:
            self.p.mutate = mutate
            r = self.trial()
            self.assertEqual((r.route, r.reason, r.batch), ("full", "processor_mismatch", None))

    def test_reject_extra_slot_and_changed_option_order(self):
        self.q["instructions"] = "[*]Which?"
        self.assertEqual(self.trial().route, "full")
        self.q["instructions"] = "Which?"
        self.s.prompt.image_prompt = lambda state, q, n: ("[*]" * n, ["x"], [str(n)])
        self.assertEqual(self.trial().reason, "changed_options")
        self.assertEqual(self.p.calls, 0)

    def test_clipped_margin_and_unsupported_processor(self):
        r = self.trial(target_xyxy=(0, 0, 224, 224))
        self.assertEqual(r.crop_xyxy, (0, 0, 256, 256))
        self.p.image_processor = object()
        self.assertEqual(self.trial().route, "full")
