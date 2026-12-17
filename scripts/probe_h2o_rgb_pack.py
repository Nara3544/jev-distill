"""Bit-exact still-image patch packing prototype (NumPy, no MLX)."""
from collections import defaultdict
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent.parent))
import math, random, statistics, time
import tracemalloc
import numpy as np

def ref(img, ps=16, tps=2, ms=2):
    C,H,W=img.shape
    gh,gw=H//ps,W//ps
    patches=np.repeat(img[None,None,...],tps,axis=1)
    patches=patches.reshape(1,1,tps,C,gh//ms,ms,ps,gw//ms,ms,ps)
    patches=patches.transpose(0,1,4,7,5,8,3,2,6,9)
    flatten=patches.reshape(1,gh*gw,C*tps*ps*ps)
    return flatten[0]

def direct(img, ps=16, tps=2, ms=2):
    C,H,W=img.shape
    gh,gw=H//ps,W//ps
    a,b=gh//ms,gw//ms
    src=img.reshape(C,a,ms,ps,b,ms,ps).transpose(1,4,2,5,0,3,6)
    out=np.empty((a,b,ms,ms,C,tps,ps,ps),dtype=img.dtype)
    out[...] = src[...,None,:,:]
    return out.reshape(gh*gw,C*tps*ps*ps)

def direct_many(imgs, ps=16, tps=2, ms=2):
    n=sum((img.shape[-2]//ps)*(img.shape[-1]//ps) for img in imgs)
    C=imgs[0].shape[0]
    out=np.empty((n,C*tps*ps*ps),dtype=imgs[0].dtype)
    pos=0
    for img in imgs:
        c,h,w=img.shape
        gh,gw=h//ps,w//ps
        a,b=gh//ms,gw//ms
        assert c==C and img.dtype==out.dtype and h%(ms*ps)==w%(ms*ps)==0
        src=img.reshape(c,a,ms,ps,b,ms,ps).transpose(1,4,2,5,0,3,6)
        view=out[pos:pos+gh*gw].reshape(a,b,ms,ms,c,tps,ps,ps)
        view[...] = src[...,None,:,:]
        pos+=gh*gw
    assert pos==n
    return out

BASE_DIMS=((256,448),(448,768),(800,1280),(960,1664),(128,128),(32,640))

def bytes_equal(a,b):
    return a.dtype==b.dtype and a.shape==b.shape and a.tobytes()==b.tobytes()

def tests():
    rng=np.random.default_rng(1920)
    count=0
    for (C,H,W) in ((3,*d) for d in BASE_DIMS):
        for dt in (np.float32,np.float16,np.float64,np.uint8):
            arr=rng.integers(0,255,size=(H,W,C),dtype=np.uint8).astype(dt)
            for im in (arr.transpose(2,0,1),arr.transpose(2,0,1).copy(),arr.transpose(2,0,1)[:,::-1,::-1]):
                assert bytes_equal(ref(im),direct(im)),(im.shape,dt,im.strides)
                count+=1
    for ps,ms in ((1,2),(8,2),(14,2),(16,1),(16,3)):
        for tps in (1,2,3):
            imgs=[rng.normal(size=(3,ps*ms*a,ps*ms*b)).astype(np.float32) for a,b in ((2,2),(3,4),(4,3))]
            assert bytes_equal(np.concatenate([ref(im,ps,tps,ms) for im in imgs]),direct_many(imgs,ps,tps,ms))
            count+=1
    a=np.array([0.0,-0.0,np.inf,-np.inf,np.nan]).astype(np.float32)
    im=np.resize(a,(3,64,64))
    assert bytes_equal(ref(im),direct(im))
    print("bit exact",count+1)

from jevdistill.h2o_rgb_pack import fast_rgb_stills
from mlx_vlm.models.qwen3_vl.processing_qwen3_vl import (
    Qwen3VLImageProcessor, _resize_video_frames,
)

tests()

from PIL import Image
import platform, sys
from PIL import __version__ as pillow_version
print(sys.version.split()[0],np.__version__,pillow_version,platform.machine())
rng=np.random.default_rng(6231)
proc=Qwen3VLImageProcessor(min_pixels=65_536,max_pixels=1_638_400)
cases=(("448-wide aligned",[(448,256)],131072),
       ("uneven screenshot -> reduced",[(1439,899)],131072),
       ("large image -> reduced",[(2560,1440)],1_638_400),
       ("full ROI uneven",[(1439,899),(237,107)],131072),
       ("two large",[(2560,1440),(2560,1440)],1_638_400),
       ("three mixed",[(768,448),(217,171),(833,515)],344064))
def noise(w,h):
    return Image.fromarray(rng.integers(0,255,size=(h,w,3),dtype=np.uint8))
def old(imgs,cap):
    return proc(imgs,max_pixels=cap)
def new(imgs,cap):
    return fast_rgb_stills(proc,imgs,resize_frames=_resize_video_frames,max_pixels=cap)
def eq(x,y):
    return x.keys()==y.keys() and all(bytes_equal(a,y[k]) for k,a in x.items())
def peak2(fun,f,cap):
    tracemalloc.start()
    out=fun(f,cap)
    _,p=tracemalloc.get_traced_memory()
    tracemalloc.stop()
    return p,sum(ar.nbytes for ar in out.values())
rows=[]
controls=random.Random(9434)
for k,dim,cap in cases:
    imgs=[noise(*d) for d in dim]
    for norm in (True,False):
        for scale in (True,False):
            proc.do_normalize,proc.do_rescale=norm,scale
            assert eq(old(imgs,cap),new(imgs,cap)),(k,scale,norm)
    proc.do_normalize=True
    proc.do_rescale=True
    for _ in range(3):
        new(imgs,cap); old(imgs,cap)
    ms=defaultdict(list)
    for _ in range(31):
        methods=[("upstream",old),("direct",new)]
        controls.shuffle(methods)
        for name,f in methods:
            t0=time.perf_counter_ns()
            f(imgs,cap)
            ms[name].append((time.perf_counter_ns()-t0)/1e6)
    result={"case":k,"output_grid":new(imgs,cap)["image_grid_thw"].tolist()}
    for name,f in [("upstream",old),("direct",new)]:
        ai=sorted(ms[name])
        peak,sz=peak2(f,imgs,cap)
        result[name]={"p50":round(statistics.median(ai),4),
                      "p95":round(ai[math.ceil(.95*len(ai))-1],4),
                      "py_np_peak_mib":round(peak/2**20,4),
                      "out_mib":round(sz/2**20,4)}
    print(result)
assert fast_rgb_stills(proc,[Image.new("RGBA",(384,288))],resize_frames=_resize_video_frames) is None
assert fast_rgb_stills(proc,[],resize_frames=_resize_video_frames) is None
o=Qwen3VLImageProcessor(temporal_patch_size=3)
assert fast_rgb_stills(o,[Image.new("RGB",(384,288))],resize_frames=_resize_video_frames) is None
print("processor-decode/resize normalization parity 24, unsupported cases 3")
