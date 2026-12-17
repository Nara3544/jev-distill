"""Offline, direct-engine smoke test, not a SystemOne benchmark."""
import os, sys, time, json, math
os.environ.update(HF_HUB_OFFLINE="1",TRANSFORMERS_OFFLINE="1")
sys.path.insert(0,"vendor/h2o-lightning-mlx")
from mlx_vllm_facade import Engine, mx
from PIL import Image, ImageDraw
e = Engine(os.path.abspath(sys.argv[1]))
e.ensure_loaded()
wanted = [e.encode(x)[0] for x in "AB"]
rows = []
for i in range(9):
    side = i % 2
    im = Image.new("RGB",(448,256),"white")
    d = ImageDraw.Draw(im)
    for j in range(2):
        x = 42+220*j+i
        d.rectangle((x,76,x+132,180),fill="red" if j==side else "blue")
    prompt = "<|im_start|>user\n<|vision_start|><|image_pad|><|vision_end|>\n赤いボタンはどちらですか？ A: 左 B: 右。AかBのみで答えてください。<|im_end|>\n<|im_start|>assistant\n"
    e.snapshot = e.last_ids = None
    t = time.perf_counter()
    ids, pixels, grid = e.process_images(prompt,[im],448*256)
    lp,_,_ = e.logprobs_at_next(ids,wanted,pixels,grid)
    ms = round((time.perf_counter()-t)*1000)
    assert all(map(math.isfinite,lp))
    rows.append(dict(ms=ms,correct=lp[side]>lp[1-side],p_left=round(1/(1+math.exp(lp[1]-lp[0])),4)))
print(json.dumps(dict(model=sys.argv[1],peak_mlx=mx.get_peak_memory(),warmup=rows[0],rows=rows[1:])))
