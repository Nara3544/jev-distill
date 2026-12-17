"""Opt-in experiment for a pinned mlx-vlm 0.7.12 still-image processor.

Call fast_rgb_stills only with the exact upstream image processor instance,
RGB Pillow stills, and the same common min_pixels/max_pixels overrides.
Unsupported inputs return None; the caller must keep the stock path.
This module does not patch the class or affect default inference.
"""
import numpy as np

def fast_rgb_stills(processor, images, *, resize_frames, min_pixels=None, max_pixels=None):
    """Return the upstream image fields (not input_ids), or None for fallback.

    resize_frames must be the matching upstream module's _resize_video_frames.
    Only known H2O RGB sizes are admitted. No dtype, resize filter, normalizer,
    spatial order, or temporal representation is changed.
    """
    if (not isinstance(images, (list,tuple)) or not images or
            any(getattr(im,"mode",None)!="RGB" or not hasattr(im,"size") for im in images) or
            (processor.patch_size,processor.temporal_patch_size,processor.merge_size)!=(16,2,2)):
        return None
    if processor.do_rescale and type(processor.rescale_factor) not in (int, float):
        return None
    ps,tps,ms=16,2,2
    sizes=[processor._resolved_size(im.height, im.width, min_pixels=min_pixels, max_pixels=max_pixels)
           for im in images]
    if any(min(h,w)<=0 or h%(ps*ms) or w%(ps*ms) for h,w in sizes):
        return None
    n=sum((h//ps)*(w//ps) for h,w in sizes)
    # RGB Pillow input (converted to uint8 by upstream) is always float32 after
    # normalization. Weighted arithmetic is exactly as in _process_one.
    C=3
    patches=np.empty((n,C*tps*ps*ps),dtype=np.float32)
    grid=[]
    pos=0
    for im,(h,w) in zip(images,sizes):
        src=np.array(im.convert("RGB")).transpose(2,0,1)
        frame=resize_frames(src[None,...],h,w)[0]
        a=frame.astype(np.float32)
        del frame, src
        if processor.do_rescale:
            factor=np.asarray(processor.rescale_factor)
            if factor.ndim!=0:
                return None
            np.multiply(a, processor.rescale_factor, out=a, casting="same_kind")
        if processor.do_normalize:
            mean=np.array(processor.image_mean,dtype=np.float32)[:,None,None]
            std=np.array(processor.image_std,dtype=np.float32)[:,None,None]
            np.subtract(a,mean,out=a)
            np.divide(a,std,out=a)
        if a.dtype!=np.float32 or a.shape!=(3,h,w):
            return None
        gh,gw=h//ps,w//ps
        shape=(gh//ms,gw//ms,ms,ms,C,tps,ps,ps)
        source=a.reshape(C,gh//ms,ms,ps,gw//ms,ms,ps).transpose(1,4,2,5,0,3,6)
        patches[pos:pos+gh*gw].reshape(shape)[...] = source[...,None,:,:]
        del a, source
        grid.append((1,gh,gw))
        pos+=gh*gw
    return {"pixel_values":patches,"image_grid_thw":np.array(grid,dtype=np.int64)}
