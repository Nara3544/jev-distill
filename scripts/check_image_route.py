"""Compare base vs image-only LoRA on held-out screenshots and UI32."""
import argparse
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from jevdistill import h2o_eval as ev, ui32
from jevdistill.image_route import ImageRoute


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--adapter", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
    import mlx.core as mx
    from jevdistill.h2o_student import H2OStudent
    mx.set_cache_limit(2 << 30)
    ui = ui32.load(str(ROOT / "data/ui32/eval.jsonl"))
    screens = [json.loads(l) for l in (ROOT / "data/screens-v3/eval.jsonl").read_text().splitlines()]
    text = [json.loads(l) for l in (ROOT / "data/dev-ja/dev_ja.jsonl").read_text().splitlines()]
    student = H2OStudent()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=False)
    def run(model, name, rows):
        records = []
        with (out / (name + ".jsonl")).open("x") as f:
            for row in rows:
                rec = ev.run(model, [row], repeat_cache=True)[0]
                f.write(json.dumps(rec, ensure_ascii=False, allow_nan=False) + "\n")
                f.flush()
                records.append(rec)
                if len(records) % 20 == 0:
                    print(name, len(records), flush=True)
        return records
    result = {"adapter": args.adapter}
    for label in ("base", "route"):
        if label == "route":
            student.load_adapters(args.adapter)
            model = ImageRoute(student)
        else:
            model = student
        student.configure_cache(256, 256 << 20)
        mixed = run(model, label + "-mixed", [r for pair in zip(ui, text) for r in pair] + text[len(ui):])
        items = ui32.items_from_recs([r for r in mixed if r["row"].get("images")])
        probs = [r["p"] for r in mixed if not r["row"].get("images")]
        result[label] = {"ui32": ui32.summarize(items)}
        if label == "base":
            base_text, base_ui = probs, items
        else:
            result["text_identical"] = probs == base_text
            result["ui_changes"] = ui32.compare(base_ui, items)
        print(label, result[label], result.get("text_identical"), flush=True)
        recs = run(model, label + "-screens", screens)
        result[label]["screens"] = ev.summarize_images(recs)
        print(label, result[label]["screens"]["image"], flush=True)
        (out / "summary.json").write_text(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
