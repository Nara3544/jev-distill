"""Offline H2O experiment. Run from project root using .venv-h2o."""
import json
import shutil
from pathlib import Path
import mlx.core as mx

src = Path("models/h2o-lightning-4b-8bit")
dst = Path("models/h2o-mlp4-experimental")

def main():
    config = json.loads((src / "config.json").read_text())
    base = config["quantization"].copy()
    assert base == dict(bits=8, group_size=64, mode="affine")
    idx = "model.safetensors.index.json"
    name = "model.safetensors"
    index = json.loads((src / idx).read_text())
    w, meta = mx.load(str(src / name), return_metadata=True)
    assert set(w) == set(index["weight_map"])
    layers = [k[:-7] for k in w if k.startswith("language_model.model.layers.") and ".mlp." in k and k.endswith(".scales")]
    assert len(layers) == 3 * config["text_config"]["num_hidden_layers"]
    dst.mkdir(exist_ok=False)
    for p in layers:
        keys = [p + "." + suffix for suffix in ("weight", "scales", "biases")]
        x = mx.dequantize(*(w[k] for k in keys), **base)
        spec = dict(base, bits=4)
        vals = mx.quantize(x, **spec)
        mx.eval(*vals)
        w.update(zip(keys, vals))
        for field in ("quantization", "quantization_config"):
            config[field][p] = spec
    for f in src.iterdir():
        if f.name in (name, idx, "config.json", "__pycache__"):
            continue
        if f.is_file():
            shutil.copy2(f, dst / f.name)
        elif f.name == "tokenizer":
            shutil.copytree(f, dst / f.name)
    index["metadata"]["total_size"] = sum(t.nbytes for t in w.values())
    for file, data in ((idx,index), ("config.json",config)):
        (dst / file).write_text(json.dumps(data, indent=2))
    mx.save_safetensors(str(dst / name), w, metadata=meta)
    (dst / "MODIFICATIONS.txt").write_text("Experimental conversion from netprojects/H2O-Lightning-4B-MLX-8bit. Language MLP projections requantized to affine 4-bit. Original README applies to upstream model only.\n")
    print(len(layers), index["metadata"])
if __name__ == "__main__":
    main()
