"""層ごとの再計算（H2OStudent._forward_checkpointed）が、新しい cache を渡す従来の前向きと同じ値・同じ勾配を出すか。
重みは読まない。手元の config を小さくした Qwen3.5 の言語側（4 層、線形注意 3 ＋ 全注意 1）を CPU で使う。mlx が無ければ飛ばす。
"""
import importlib.util
import json
import os
import unittest
from types import SimpleNamespace

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CFG = os.path.join(ROOT, "models", "h2o-lightning-4b-8bit", "config.json")
HAVE = importlib.util.find_spec("mlx") is not None and importlib.util.find_spec("mlx_vlm") is not None and os.path.exists(CFG)


@unittest.skipUnless(HAVE, "mlx / mlx_vlm / 手元の config が無い")
class GradCheckpoint(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import mlx.core as mx

        cls.mx = mx
        cls._device = mx.default_device()
        mx.set_default_device(mx.cpu)

    @classmethod
    def tearDownClass(cls):
        cls.mx.set_default_device(cls._device)

    def test_same_value_and_grad_as_fresh_cache(self):
        import mlx.core as mx
        import mlx.nn as nn
        from mlx.utils import tree_flatten
        from mlx_vlm.models.qwen3_5.config import TextConfig
        from mlx_vlm.models.qwen3_5.language import LanguageModel
        from mlx_vlm.trainer.peft import LoRALinear

        from jevdistill.h2o_student import H2OStudent

        with open(CFG, encoding="utf-8") as f:
            cfg = json.load(f)["text_config"]
        small = dict(cfg, hidden_size=64, intermediate_size=128, num_hidden_layers=4, num_attention_heads=4,
                     num_key_value_heads=2, head_dim=16, linear_num_key_heads=2, linear_num_value_heads=4,
                     linear_key_head_dim=16, linear_value_head_dim=16, vocab_size=128)
        rp = dict(small.get("rope_parameters") or {})
        if rp:
            rp["mrope_section"] = [1, 1, 0]
            small["rope_parameters"] = rp
        small.pop("quantization", None)
        mx.random.seed(3)
        lm = LanguageModel(TextConfig.from_dict(small))
        lm.freeze()
        layer = lm.model.layers[0].mlp
        layer.down_proj = LoRALinear.from_base(layer.down_proj, r=4, scale=2.0)
        attn = lm.model.layers[3].self_attn
        attn.q_proj = LoRALinear.from_base(attn.q_proj, r=4, scale=2.0)
        for m in (layer.down_proj, attn.q_proj):
            m.lora_b = mx.random.normal(m.lora_b.shape) * 0.1
        lm.train()

        st = SimpleNamespace(lm=lm)
        S = 37
        emb = mx.random.normal((1, S, 64))
        pos = mx.broadcast_to(mx.arange(S)[None, None], (3, 1, S))
        ids = mx.zeros((1, S), dtype=mx.int32)

        def plain():
            return lm.model(ids, inputs_embeds=emb, cache=lm.make_cache(), position_ids=pos)[0, -1].sum()

        def ckpt():
            return H2OStudent._forward_checkpointed(st, emb, pos)[0, -1].sum()

        v0, g0 = nn.value_and_grad(lm, plain)()
        v1, g1 = nn.value_and_grad(lm, ckpt)()
        mx.eval(v0, g0, v1, g1)
        self.assertAlmostEqual(v0.item(), v1.item(), places=5)
        f0, f1 = dict(tree_flatten(g0)), dict(tree_flatten(g1))
        self.assertEqual(set(f0), set(f1))
        self.assertTrue(f0)
        for k in f0:
            self.assertTrue(mx.allclose(f0[k], f1[k], atol=1e-5, rtol=1e-4).item(), k)
        # 2 回目も同じ（再計算で状態が書き換わっていない）
        v2, g2 = nn.value_and_grad(lm, ckpt)()
        mx.eval(v2, g2)
        self.assertAlmostEqual(v1.item(), v2.item(), places=6)

    def test_adaptive_checkpoint_policy(self):
        from jevdistill.h2o_student import H2OStudent

        st = object.__new__(H2OStudent)
        st.grad_checkpoint = True
        st.grad_checkpoint_skip_text_tokens = 0
        st.model = SimpleNamespace(training=True)
        txt = lambda n: {"pixel_values": None, "n_tokens": n, "ids": [0] * n}
        img = lambda n: {"pixel_values": object(), "n_tokens": n, "ids": [0] * n}

        # 既定（skip=0）は長さに関わらず常に再計算
        self.assertTrue(st.should_grad_checkpoint(txt(100)))
        self.assertTrue(st.should_grad_checkpoint(txt(500)))
        self.assertTrue(st.should_grad_checkpoint(img(100)))

        # 閾値 153: 短文のみ省略、長文と画像は常に再計算
        st.grad_checkpoint_skip_text_tokens = 153
        self.assertFalse(st.should_grad_checkpoint(txt(152)))
        self.assertFalse(st.should_grad_checkpoint(txt(153)))
        self.assertTrue(st.should_grad_checkpoint(txt(154)))
        self.assertTrue(st.should_grad_checkpoint(img(100)))

        # 再計算自体が無効、または推論時は False
        st.grad_checkpoint = False
        self.assertFalse(st.should_grad_checkpoint(txt(500)))
        self.assertFalse(st.should_grad_checkpoint(img(100)))
        st.grad_checkpoint = True
        st.model.training = False
        self.assertFalse(st.should_grad_checkpoint(txt(500)))

    def test_adaptive_short_text_matches_full_checkpoint_value_and_grad(self):
        import mlx.core as mx
        import mlx.nn as nn
        from mlx.utils import tree_flatten
        from mlx_vlm.models.base import InputEmbeddingsFeatures
        from mlx_vlm.models.qwen3_5.config import TextConfig
        from mlx_vlm.models.qwen3_5.language import LanguageModel
        from mlx_vlm.trainer.peft import LoRALinear

        from jevdistill.h2o_student import H2OStudent

        with open(CFG, encoding="utf-8") as f:
            cfg = json.load(f)["text_config"]
        small = dict(cfg, hidden_size=64, intermediate_size=128, num_hidden_layers=4, num_attention_heads=4,
                     num_key_value_heads=2, head_dim=16, linear_num_key_heads=2, linear_num_value_heads=4,
                     linear_key_head_dim=16, linear_value_head_dim=16, vocab_size=128)
        rp = dict(small.get("rope_parameters") or {})
        if rp:
            rp["mrope_section"] = [1, 1, 0]
            small["rope_parameters"] = rp
        small.pop("quantization", None)
        mx.random.seed(5)
        lm = LanguageModel(TextConfig.from_dict(small))
        lm.freeze()
        lm.model.layers[0].mlp.down_proj = LoRALinear.from_base(lm.model.layers[0].mlp.down_proj, r=4, scale=2.0)
        lm.model.layers[3].self_attn.q_proj = LoRALinear.from_base(lm.model.layers[3].self_attn.q_proj, r=4, scale=2.0)
        for m in (lm.model.layers[0].mlp.down_proj, lm.model.layers[3].self_attn.q_proj):
            m.lora_b = mx.random.normal(m.lora_b.shape) * 0.1
        lm.train()

        st = object.__new__(H2OStudent)
        st.lm = lm
        st.embed = lm.model.embed_tokens
        st.cache_labels = False
        st._labels = {}
        st._label_weights = None
        st.profile = None
        st.grad_checkpoint = True
        st.grad_checkpoint_skip_text_tokens = 0

        calls = []
        orig_ckpt = H2OStudent._forward_checkpointed

        def tracked_ckpt(emb, pos):
            calls.append(emb.shape[1])
            return orig_ckpt(st, emb, pos)

        st._forward_checkpointed = tracked_ckpt

        def get_input_embeddings(input_ids, pixel_values=None, **kw):
            emb = lm.model.embed_tokens(input_ids)
            pos = mx.broadcast_to(mx.arange(input_ids.shape[1])[None, None], (3, 1, input_ids.shape[1]))
            return InputEmbeddingsFeatures(inputs_embeds=emb, position_ids=pos)

        st.model = SimpleNamespace(training=True, get_input_embeddings=get_input_embeddings)

        def make_prep(length, with_image=False):
            return {
                "ids": [i % 32 for i in range(length)],
                "pixel_values": mx.zeros((1, 4)) if with_image else None,
                "grid": mx.array([[1, 2, 2]]) if with_image else None,
                "image_key": b"k" if with_image else None,
                "label_key": (1, 2),
                "label_tok": mx.array([1, 2], dtype=mx.int32),
                "n_tokens": length,
            }

        st._image_features = lambda p: mx.zeros((1, 4))
        holder = {}

        def loss_fn():
            return st.label_logits(holder["prep"], use_vision_cache=True).sum()

        vg = nn.value_and_grad(lm, loss_fn)

        # 1) 短文（16 <= skip=20）: skip=0 と skip=20 で値と勾配が一致、かつ skip=20 は _forward_checkpointed を呼ばない
        holder["prep"] = make_prep(16, with_image=False)
        st.grad_checkpoint_skip_text_tokens = 0
        v0, g0 = vg()
        mx.eval(v0, g0)
        self.assertEqual(calls, [16])

        calls.clear()
        st.grad_checkpoint_skip_text_tokens = 20
        v1, g1 = vg()
        mx.eval(v1, g1)
        self.assertEqual(calls, [])
        self.assertAlmostEqual(v0.item(), v1.item(), places=5)
        f0, f1 = dict(tree_flatten(g0)), dict(tree_flatten(g1))
        self.assertEqual(set(f0), set(f1))
        for k in f0:
            self.assertTrue(mx.allclose(f0[k], f1[k], atol=1e-5, rtol=1e-4).item(), k)

        # 2) 長文（25 > skip=20）と画像（16 <= skip=20）は常に _forward_checkpointed を通る
        calls.clear()
        holder["prep"] = make_prep(25, with_image=False)
        v_long, g_long = vg()
        mx.eval(v_long, g_long)
        self.assertEqual(calls, [25])

        calls.clear()
        holder["prep"] = make_prep(16, with_image=True)
        v_img, g_img = vg()
        mx.eval(v_img, g_img)
        self.assertEqual(calls, [16])


if __name__ == "__main__":
    unittest.main()
