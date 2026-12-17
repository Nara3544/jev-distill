"""Compare global downsampling vs a conservative oracle crop for rendered evidence.

No OCR, models, runtime API, or network required. Existing Pillow, NumPy and JP
Noto Sans/Serif CJK TTC files are needed. Claude/H2O/Jev not called.
The 8/255 threshold measures a pixel contrast change, not model accuracy.
"""
import math, json
import os
from functools import lru_cache
from itertools import product
from PIL import Image, ImageDraw, ImageFont
import numpy as np

P=os.environ.get("ROI_FONT_DIR", "/usr/share/fonts/opentype/noto")
FONTS=["NotoSansCJK-Regular.ttc","NotoSerifCJK-Regular.ttc"]
TYPES=[("digits","0831","0881"),("dense","未決済","末決済"),("dakuten","はずれ","ばずれ"),("mixed","口座47","ロ座47")]
DIMS=[(768,448),(1440,900),(2560,1440)]
SIZES=[8,10,12,14,16,20]
THEMES=[("light",255,12),("gray",246,160),("dark",33,221)]
MIN=65_536
CAPS={"baseline":1_638_400,"low":131_072}
BICUBIC=Image.Resampling.BICUBIC
MARGIN=16
TOKEN_LIMIT=224
SAFE_GLYPH=12

# Same formula as pinned v0.7.12 processor, for synthetic sizes.
def dims(w,h,cap):
    a,b=round(w/32)*32,round(h/32)*32
    if a*b>cap:
        v=math.sqrt(w*h/cap)
        a,b=max(32,math.floor(w/v/32)*32),max(32,math.floor(h/v/32)*32)
    elif a*b<MIN:
        v=math.sqrt(MIN/(w*h))
        a,b=math.ceil(w*v/32)*32,math.ceil(h*v/32)*32
    return a,b

def tok(dim):
    return math.prod(dim)//1024

@lru_cache(maxsize=64)
def font(name,size):
    f=ImageFont.truetype(P+"/"+name,size,index=0)
    assert f.getname()[0].endswith("JP"), f.getname()
    return f

def rect_area(b):
    return (b[2]-b[0])*(b[3]-b[1])
def rect_union(*bs):
    return (*map(min,zip(*(b[:2] for b in bs))),*map(max,zip(*(b[2:] for b in bs))))
def bound(b,dim):
    return max(0,b[0]),max(0,b[1]),min(dim[0],b[2]),min(dim[1],b[3])

def pair(dim, size, ft, theme, typ, spread):
    w,h=dim
    _,bg,fg=theme
    _,txt,alt=typ
    f=font(ft,size)
    x,y=round(w*.15)+3,round(h*.35)+1
    x2=x + (6*size+28 if spread=="clustered" else round(w*.70))
    # Route uses the supplied evidence boxes, not which state / pair label is correct.
    b1=(x,y,x+size*4+8,y+size+4)
    b2=(x2,y,x2+size*4+8,y+size+4)
    frames=[]
    for left,right in ((txt,alt),(alt,txt)):
        im=Image.new("L",dim,bg)
        d=ImageDraw.Draw(im)
        for b,s in ((b1,left),(b2,right)):
            d.rounded_rectangle((b[0]-3,b[1]-3,b[2]+3,b[3]+3),3,outline=(bg+fg)//2)
            d.text((b[0]+3,b[1]+2),s,font=f,fill=fg,anchor="lt")
        frames.append(im)
    crop=bound(rect_union(tuple(v+j for v,j in zip(b1,(-MARGIN,-MARGIN,MARGIN,MARGIN))),
                          tuple(v+j for v,j in zip(b2,(-MARGIN,-MARGIN,MARGIN,MARGIN)))),dim)
    return frames,crop

def probe(frames, crop, output):
    src=[im if crop is None else im.crop(crop) for im in frames]
    a,b=(np.asarray(im.resize(output,BICUBIC),dtype=np.int16) for im in src)
    diff=np.abs(a-b)
    return int(diff.max()),int((diff>=8).sum()),int(np.square(diff.astype(np.int32)).sum())

@lru_cache(maxsize=128)
def max_single_view(dim, budget):
    """Highest actual token count attainable with the stock resize.

    Only max_pixels changes. Keep the same input aspect ratio, the same
    size rounding and the original processor's one-image shape contract.
    Enumerate all transitions through the budget without tying cap to
    budget*1024: even larger caps can round down to a legal token count.
    """
    w, h = dim
    max_cap = CAPS["baseline"]
    nominal = round(w/32) * round(h/32) * 1024
    cuts = {1, max_cap, max(1, min(max_cap, nominal))}
    for d in dim:
        for k in range(1, math.ceil(d/32)+1):
            threshold = (32*k)**2 * w*h // d**2
            cuts.update(max(1, min(max_cap, threshold+j)) for j in (-1,0,1,2))
    legal = {shape for cap in cuts if tok(shape := dims(w,h,cap)) <= budget}
    if not legal:
        raise ValueError("no possible single view in candidate budget")
    return max(legal, key=lambda shape: (
        tok(shape), min(shape[0]/w, shape[1]/h), shape,
    ))


def route(dim,crop,size,policy):
    base=dims(*dim,CAPS["baseline"])
    low=dims(*dim,CAPS["low"])
    if policy=="static":
        return "overview", (None,low),tok(low),CAPS["low"]
    s=min(1,low[0]/dim[0],low[1]/dim[1])
    if size*s>=SAFE_GLYPH and tok(low)<tok(base):
        return "overview", (None,low),tok(low),CAPS["low"]
    wh=(crop[2]-crop[0],crop[3]-crop[1])
    # All required spans must fit the same crop; reject if excessive irrelevant area.
    if rect_area(crop) <= .35*math.prod(dim):
        for cap in (131072,98304,65536):
            a,b=dims(*dim,cap),dims(*wh,cap)
            s=min(1,b[0]/wh[0],b[1]/wh[1])
            n=tok(a)+tok(b)
            if size*s>=SAFE_GLYPH and n<=TOKEN_LIMIT and n<tok(base):
                return "roi", (crop,b),n,cap
    return "baseline", (None,base),tok(base),CAPS["baseline"]

def counts(rows,tag):
    sel=[x for x in rows if x["group"]==tag] if tag else rows
    n=len(sel)
    flag=lambda p:sum(p(x) for x in sel)
    return {"n":n,"baseline_blind":flag(lambda x:x["baseline"][0]<8),
            "static_blind_given_visible":flag(lambda x:x["baseline"][0]>=8>x["static"][0]),
            "matched_blind_given_visible":flag(lambda x:x["baseline"][0]>=8>x["matched"][0]),
            "old_matched_blind_given_visible":flag(lambda x:x["baseline"][0]>=8>x["old_matched"][0]),
            "stronger_single_shape":flag(lambda x:x["shape"] is not None and tok(x["shape"])>tok(x["old_shape"])),
            "guard_blind_given_visible":flag(lambda x:x["baseline"][0]>=8>x["guard"][0]),
            "kept_tiny_under8pct_static":flag(lambda x:x["baseline"][2]>100 and x["static"][2] <= .08*x["baseline"][2]),
            "kept_tiny_under8pct_guard":flag(lambda x:x["baseline"][2]>100 and x["guard"][2] <= .08*x["baseline"][2]),
            "roi_energy_beats_matched":flag(lambda x:x["route"]=="roi" and x["guard"][2]>x["matched"][2]),
            "static_blind_roi":flag(lambda x:x["route"]=="roi" and x["baseline"][0]>=8>x["static"][0]),
            "static_blind_fallback":flag(lambda x:x["route"]=="baseline" and x["baseline"][0]>=8>x["static"][0]),
            "guard_blind_all":flag(lambda x:x["guard"][0]<8),
            "roi_matched_blind_but_local_visible":flag(lambda x:x["route"]=="roi" and x["guard"][0]>=8>x["matched"][0]),
            "route": {k:flag(lambda x:x["route"]==k) for k in ("baseline","roi","overview")},
            "tokens_baseline":sum(x["base_tok"] for x in sel)/n,
            "tokens_static":sum(x["static_tok"] for x in sel)/n,
            "tokens_guard":sum(x["guard_tok"] for x in sel)/n}

def main():
    rows=[]
    for dim,size,ft,theme,typ,spread in product(DIMS,SIZES,FONTS,THEMES,TYPES,("clustered","spread")):
        ims,crop=pair(dim,size,ft,theme,typ,spread)
        base=dims(*dim,CAPS["baseline"])
        sig=probe(ims,None,base)
        _,(box,sh),nt,_=route(dim,crop,size,"static")
        kind,(box2,gh),ng,cap=route(dim,crop,size,"guard")
        a=probe(ims,box,sh)
        # Compare best of global and crop when a two-image route is used.
        g=probe(ims,box2,gh) if kind=="roi" else a if kind=="overview" else sig
        if kind=="roi":
            overview=dims(*dim,cap)
            o=a if overview==sh else probe(ims,None,overview)
            g=tuple(max(m,n) for m,n in zip(o,g))
            old_single = max(
                {dims(*dim,i*1024) for i in range(max(1,ng-64),ng+1)},
                key=lambda shape:(tok(shape), min(shape[0]/dim[0],shape[1]/dim[1]),shape),
            )
            single=max_single_view(dim,ng)
            assert tok(old_single)<=tok(single)<=ng
            matched=probe(ims,None,single)
            old_matched=matched if old_single==single else probe(ims,None,old_single)
        else:
            matched=g
            old_matched=g
            old_single=single=None
        rows.append({"group":spread,"dim":dim,"font_size":size,"font":ft,"theme":theme[0],
                     "label":typ[0],"route":kind,"baseline":sig,"static":a,"guard":g,"matched":matched,"old_matched":old_matched,
                     "old_shape":old_single,"shape":single,
                     "base_tok":tok(base),"static_tok":nt,"guard_tok":ng,"crop":crop})
    print(json.dumps({x or "all":counts(rows,x) for x in (None,"clustered","spread")}))
    src=lambda x:(x["dim"],x["font_size"],x["font"],x["theme"],x["label"])
    print("contrast_counterexamples",[(src(x),x["baseline"],x["static"],x["guard"]) for x in rows if x["baseline"][0]>=8>x["static"][0]][:3])
    print("overview_residual_loss",[(src(x),x["baseline"],x["guard"]) for x in rows if x["route"]=="overview" and x["baseline"][2]>100 and x["guard"][2]<=.20*x["baseline"][2]][:4])
    print("roi_examples",[(src(x),x["crop"],x["base_tok"], x["guard_tok"],x["baseline"],x["matched"],x["guard"]) for x in rows if x["route"]=="roi" and x["matched"][0]<8 <= x["guard"][0] and x["baseline"][0]>=8][:4])
    print("coverage_counterexample",[(src(x),x["crop"],x["base_tok"],x["static_tok"],x["guard_tok"]) for x in rows if x["group"]=="spread" and x["font_size"]==14 and x["route"]=="baseline"][:2])
if __name__=="__main__":
    main()
