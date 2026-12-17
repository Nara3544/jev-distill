"""Direct MLX image regression test. No HTTP, no remote inputs."""
import os, sys, time, json, math, statistics
from pathlib import Path
os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root/"vendor/h2o-lightning-mlx"))
from mlx_vllm_facade import Engine, mx
from PIL import Image, ImageDraw, ImageFont

def case(i, side):
    im = Image.new("RGB",(768,448),"#eef2fa")
    d = ImageDraw.Draw(im)
    font = lambda n: ImageFont.truetype("/System/Library/Fonts/Helvetica.ttc",n)
    d.text((45,32),"Workspace  /  Tasks",font=font(29),fill="#142339")
    kind = i%4
    target = ["緑色のボタン","番号 "+str(731+i),"チェック済みの項目","進捗バーが長い項目"][kind]
    for j in range(2):
        x = 40+j*358
        d.rounded_rectangle((x,112,x+329,396),16,fill="white")
        d.text((x+26,140),"Project "+str(20+i+j),font=font(22),fill="#435164")
        yes = j==side
        y = 213+i*3
        if kind==0:
            d.rounded_rectangle((x+35,y,x+290,y+68),9,fill="#008650" if yes else "#4356bc")
        if kind==1:
            d.text((x+90,y),str(731+i if yes else 713+i),font=font(38-i),fill="black")
        if kind==2:
            d.rectangle((x+50,y,x+94,y+44),outline="black",width=3)
            if yes: d.line([(x+56,y+20),(x+68,y+34),(x+88,y+8)],fill="black",width=6)
        if kind==3:
            d.rectangle((x+28,y,x+297,y+23),fill="#ddd")
            d.rectangle((x+28,y,x+(244-i if yes else 100+i),y+23),fill="#335abb")
    return im,target

def run():
    e = Engine(str(Path(sys.argv[1]).resolve()))
    e.ensure_loaded()
    wanted = [e.encode(x)[0] for x in "AB"]
    rows=[]
    for i in range(-1,12):
        for side in (0,1):
            im,target=case(i,side)
            prompt="<|im_start|>user\n<|vision_start|><|image_pad|><|vision_end|>\n"+target+"はどちらですか？ A: 左 B: 右。AかBのみで答えてください。<|im_end|>\n<|im_start|>assistant\n"
            for cap in ([344064,131072] if (i+side)%2 else [131072,344064]):
                e.snapshot=e.last_ids=None
                t=time.perf_counter()
                ids,pixels,grid=e.process_images(prompt,[im],cap)
                lp,_,_=e.logprobs_at_next(ids,wanted,pixels,grid)
                ms=round(1000*(time.perf_counter()-t),2)
                assert all(map(math.isfinite,lp))
                if i>=0:
                    rows.append(dict(pair=i,side=side,cap=cap,tokens=len(ids),ms=ms,correct=lp[side]>lp[1-side],p=1/(1+math.exp(lp[1-side]-lp[side]))))
    return dict(model=sys.argv[1],rows=rows)

if __name__=="__main__":
    result=run()
    for cap in (344064,131072):
        r=[x for x in result["rows"] if x["cap"]==cap]
        print(cap,len(r),sum(x["correct"] for x in r),statistics.median(x["ms"] for x in r),r[0]["tokens"],sum((1-x["p"])**2 for x in r)/len(r))
    (root/"results"/(Path(sys.argv[1]).name+"-pairs.json")).write_text(json.dumps(result,indent=2))
