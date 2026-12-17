"""Loss-only fail-stop regression for train_h2o_student.py, no MLX/model needed.

Execute the actual training loop from its AST with tiny protocol fakes. This
tests which real control-flow branches can save, not the math of an MLX update.
"""
from __future__ import annotations

import ast
import math
import pathlib
import unittest
from types import SimpleNamespace as NS


SCRIPT = pathlib.Path(__file__).resolve().parents[1] / "scripts" / "train_h2o_student.py"
_UNSET = object()


class _Scalar:
    def __init__(self, value):
        self.value = value

    def item(self):
        return self.value

    def __truediv__(self, value):
        return _Scalar(self.value / value)

    def __add__(self, other):
        return _Scalar(self.value + other.value)


def _compile_loop(script):
    parsed = ast.parse(script.read_text(encoding="utf-8"), str(script))
    main = next(
        node for node in parsed.body
        if isinstance(node, ast.FunctionDef) and node.name == "main"
    )
    start = next(
        index for index, node in enumerate(main.body)
        if isinstance(node, ast.Assign)
        and any(isinstance(target, ast.Name) and target.id == "meter" for target in node.targets)
    )
    loop = ast.Module(body=main.body[start:], type_ignores=[])
    # The vision-cache integration defines this explicit preparation argument.
    # Derive which contract is under test from the independently selected
    # trainer constructor, not from the call to prepare we seek to verify.
    vision_cache_enabled = any(
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == "H2OStudent"
        and any(k.arg == "vision_cache_entries" for k in node.keywords)
        for node in ast.walk(main)
    )
    return compile(loop, str(script), "exec"), vision_cache_enabled


def _run(losses, *, accum=1):
    """Use distinguishable memory/disk state so early writes are observable."""
    def footprint_meter():
        meter = NS(stop=lambda: {})
        meter.start = lambda: meter
        return meter

    calls = []
    logs = []
    pending = iter(losses)
    code, vision_cache_enabled = _compile_loop(SCRIPT)
    # Mock last known valid on-disk artifacts. None yet exists for "final".
    saved = {"ckpt": (0, 0, 10.0), "best": (0, 0, 10.0)}
    model = NS(value=10.0, trainable_parameters=lambda: {"weight": model.value})
    optimizer = NS(step=_Scalar(0), state={"step": 0})

    def update(model, g):
        optimizer.state["step"] += 1
        optimizer.step = _Scalar(optimizer.state["step"])
        model.value += g.item()
        calls.append(("update", optimizer.state["step"]))

    optimizer.update = update

    def save(name, step, extra=None):
        calls.append(("save", name, step))
        saved[name] = (step, optimizer.state["step"], model.value)

    def value_and_grad():
        loss = next(pending)
        # A bad loss would lead to a bad update if allowed to pass.
        return _Scalar(loss), _Scalar(-1.0 if math.isfinite(loss) else math.nan)

    def evaluate():
        calls.append(("dev_eval", optimizer.state["step"]))
        return {"img_acc": 1.0, "img_nll": 0.5, "text_kl": 0.3}

    def clip(g, threshold):
        calls.append(("clip", optimizer.state["step"]))
        return g, _Scalar(abs(g.item()))

    def prepare(row, *, cache_vision=_UNSET):
        if vision_cache_enabled:
            if cache_vision is not True:
                raise AssertionError("training rows must explicitly prepare a cacheable vision key")
        elif cache_vision is not _UNSET:
            raise AssertionError("unexpected vision-cache argument in the original trainer")
        return {"n_tokens": 12}

    def vision_cache_stats():
        if not vision_cache_enabled:
            raise AssertionError("unexpected cache stats in the original trainer")
        return {}

    scope = dict(
        a=NS(steps=len(losses) // accum, grad_accum=accum, max_tokens=1024,
             clip=1.0, vision_cache=0, eval_every=1, save_every=1),
        FootprintMeter=footprint_meter,
        math=math,
        time=NS(time=lambda: 0),
        st=NS(
            model=model,
            _vision_cache={},
            prepare=prepare,
            vision_cache_stats=vision_cache_stats,
        ),
        mx=NS(eval=lambda *args: None, get_peak_memory=lambda: 0),
        opt=optimizer,
        optim=NS(clip_grad_norm=clip),
        tree_map=lambda fn, x, *rest: fn(x, *rest),
        sched=lambda step: _Scalar(0.1),
        step0=0,
        holder={},
        weights={"teacher": {}},
        draw=lambda step, j: ("teacher", {"id": str(step)}),
        vg=value_and_grad,
        save=save,
        dev_eval=evaluate,
        base_dev={"img_acc": 1.0, "img_nll": 0.6},
        best=None,
        log=lambda **data: logs.append(data),
        sys=NS(exit=lambda message: (_ for _ in ()).throw(SystemExit(message))),
    )
    try:
        exec(code, scope)
    except SystemExit as exc:
        return saved, calls, logs, str(exc)
    return saved, calls, logs, None



class TestH2oNonfiniteLoss(unittest.TestCase):
    def test_nonfinite_first_loss_leaves_existing_artifacts_untouched(self):
        for x in (math.nan, math.inf, -math.inf):
            with self.subTest(loss=x):
                saved, calls, logs, err = _run([x])
                self.assertEqual(saved, {"ckpt": (0, 0, 10.0), "best": (0, 0, 10.0)})
                self.assertEqual(calls, [])
                self.assertEqual(
                    logs, [{"kind": "nonfinite", "stage": "loss", "attempted_step": 1}]
                )
                self.assertIn("step 1", err)

    def test_bad_second_step_never_resaves_first_step_or_calls_dev(self):
        saved, calls, logs, err = _run([1.0, math.nan])
        self.assertEqual(saved, {"ckpt": (1, 1, 9.0), "best": (1, 1, 9.0)})
        self.assertEqual(
            calls,
            [("clip", 0), ("update", 1), ("dev_eval", 1),
             ("save", "best", 1), ("save", "ckpt", 1)],
        )
        self.assertIn("step 2", err)
        self.assertEqual(logs[-1], {"kind": "nonfinite", "stage": "loss", "attempted_step": 2})

    def test_finite_individual_losses_overflow_cumulative_before_update(self):
        saved, calls, logs, err = _run([1e308, 1e308], accum=2)
        self.assertEqual(saved, {"ckpt": (0, 0, 10.0), "best": (0, 0, 10.0)})
        self.assertEqual(calls, [])
        self.assertEqual(logs[-1], {
            "kind": "nonfinite", "stage": "accumulated_loss", "attempted_step": 1,
        })
        self.assertIn("step 1", err)

    def test_finite_loss_preserves_expected_save_timeline(self):
        saved, calls, logs, err = _run([0.2, 0.4])
        self.assertIsNone(err)
        self.assertEqual(
            saved, {"ckpt": (2, 2, 8.0), "best": (1, 1, 9.0), "final": (2, 2, 8.0)}
        )
        self.assertEqual([c for c in calls if c[0] == "update"], [("update", 1), ("update", 2)])
        self.assertFalse(any(record["kind"] == "nonfinite" for record in logs))


if __name__ == "__main__":
    unittest.main()
