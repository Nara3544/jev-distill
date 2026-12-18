"""Compare two short LoRA runs from identical weights. No checkpoints retained."""
import json
import os
import sys
import tempfile
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
from jevdistill.h2o_student import H2OStudent, distill_loss
from jevdistill.memory import FootprintMeter


def trial(st, init, rows, limit):
    st.model.load_weights(init, strict=False)
    st.model.eval()
    st.configure_cache(limit)
    meter=FootprintMeter().start()
    refs=[st.predict(st.prepare(r),use_vision_cache=True) for r in rows]
    record=dict(refs=refs, reference=meter.stop(), ref_cache=st._vision_cache.stats())
    st.configure_cache(limit)
    st.model.train()
    opt=optim.SGD(learning_rate=1e-5)
    meter=FootprintMeter().start()
    losses=[]
    def loss_fn():
        return distill_loss(st.label_logits(prep),prep,w_gold=1.)[0]
    vg=nn.value_and_grad(st.model,loss_fn)
    for r,ref in zip(rows,refs):
        prep=st.prepare(r)
        prep["ref"]=ref
        loss,grad=vg()
        opt.update(st.model,grad)
        mx.eval(loss,st.model.trainable_parameters())
        losses.append(loss.item())
    record.update(training=meter.stop(),train_cache=st._vision_cache.stats(),loss=losses)
    st.model.eval()
    record["after"]=[st.predict(st.prepare(r)) for r in rows]
    return record


def main():
    rows=[json.loads(s) for s in (ROOT / "data" / "screens-v3" / "train.jsonl").read_text().splitlines()[:2]]*2
    assert len(rows)==4
    mx.random.seed(0)
    st=H2OStudent()
    assert st.add_lora(layers=[31],rank=4)
    with tempfile.TemporaryDirectory() as d:
        st.save_adapters(d)
        a,b=[trial(st,os.path.join(d,"adapters.safetensors"),rows,n) for n in (0,256)]
    for key in ("refs","after","loss"):
        assert a[key]==b[key],key
    assert b["train_cache"]["hits"]>=2
    (ROOT / "results" / "training_cache_ab.json").write_text(json.dumps([a,b],indent=2))
    for x in (a,b):
        print(x["train_cache"],*[x[k]["phys_footprint_peak_gb"] for k in ("reference","training")])


if __name__=="__main__":
    main()
