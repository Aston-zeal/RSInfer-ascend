"""Single-lane verification commit. No cross-layer temporary or dynamic host index."""
import torch
import triton
import triton.language as tl


@triton.jit
def _commit40(Dst, Src, Slot, Step, Lane, Status, INDEX: tl.constexpr,
              SLOTS: tl.constexpr, LANES: tl.constexpr, WIDTH: tl.constexpr,
              TILES: tl.constexpr, TILE: tl.constexpr):
    pid=tl.program_id(0)
    layer=(pid//TILES).to(tl.int64)
    col=(pid%TILES)*TILE+tl.arange(0,TILE)
    slot=tl.load(Slot).to(tl.int64)
    step=tl.load(Step).to(tl.int64)
    lane=tl.load(Lane).to(tl.int64)
    valid=(slot>=0)&(slot<SLOTS)&(step>=0)&(step<4)&(lane==0)
    # Exactly one writer per launch. Missing writes fail closed.
    tl.store(Status+INDEX,valid.to(tl.int32),mask=pid==0)
    active=(col<WIDTH)&valid
    src=(layer*LANES*4+step)*WIDTH
    dst=(layer*SLOTS+slot)*WIDTH
    values=tl.load(Src+src+col,mask=active,other=0.)
    tl.store(Dst+dst+col,values,mask=active)


def commit40(pools,stages,cache,steps,lanes,count,owner=None):
    audit=count in (1,2,3,40,41,42) or count%128==0
    slots=pools[0].shape[1]
    device=pools[0].device
    if any(t.shape!=(1,) or t.device!=device or t.dtype not in (torch.int32,torch.int64)
           for t in (cache,steps,lanes)):
        raise RuntimeError("C40 invalid device index")
    if audit and (int(lanes.item())!=0 or not 0<=int(steps.item())<4 or not 0<=int(cache.item())<slots):
        raise RuntimeError("C40 invalid lane, step or slot")
    # Validate both writes before issuing the first one.
    for dst,src,shape in zip(pools,stages,((2560,3),(12,128,128)),strict=True):
        if (dst.shape!=(36,slots,*shape) or src.shape!=(36,stages[0].shape[1],4,*shape)
            or src.shape[1]<1 or not dst.is_contiguous() or not src.is_contiguous()
            or dst.dtype!=src.dtype or dst.dtype not in (torch.bfloat16,torch.float32)
            or dst.device!=device or src.device!=device or dst.data_ptr()==src.data_ptr()):
            raise RuntimeError("C40 invalid pool layout")
    active=(owner is not None and steps.dtype==torch.int64 and device.type=="npu"
            and not torch.npu.is_current_stream_capturing())
    if active:
        current=torch.npu.current_stream(device)
        signature=(owner.generation,current,
                   tuple((x.data_ptr(),x.shape,x.dtype,x.device) for x in (*pools,*stages)),
                   cache.dtype,steps.dtype,lanes.dtype)
        site=getattr(owner,"_dl89",None)
        if site is not None and signature!=site[0]:
            # Do not replay with a new pool binding, stream or generation.
            active=False
        elif site is None and getattr(owner,"_warm89",None)!=signature:
            status=_dispatch89(pools,stages,cache,steps,lanes,slots,device)
            owner._warm89=signature
            return _checked89(pools,stages,cache,steps,lanes,count,audit,status)
    if not active:
        status=_dispatch89(pools,stages,cache,steps,lanes,slots,device)
    else:
        if site is None:
            args=tuple(x.clone() for x in (cache,steps,lanes))
            graph=torch.npu.NPUGraph()
            stream=torch.npu.Stream()
            stream.wait_stream(current)
            try:
                with torch.npu.graph(graph,stream=stream):
                    flags=_dispatch89(pools,stages,*args,slots,device)
            finally:
                current.wait_stream(stream)
            owner._dl89=site=(signature,graph,stream,args,flags,pools,stages)
            print("DL89_CAPTURED",count,flush=True)
        else:
            for dst,src in zip(site[3],(cache,steps,lanes),strict=True):
                dst.copy_(src)
        site[1].replay()
        # Keep the receipt independent, including if a caller retains it.
        status=site[4].clone()
        if audit:
            if any(not torch.equal(a,b) for a,b in zip(site[3],(cache,steps,lanes),strict=True)):
                raise RuntimeError("DL89 stale graph inputs")
            print("DL89_GDN",count,flush=True)
    return _checked89(pools,stages,cache,steps,lanes,count,audit,status)


def _checked89(pools,stages,cache,steps,lanes,count,audit,status):

    if audit:
        for dst,src in zip(pools,stages,strict=True):
            if not torch.equal(dst[:,cache.long()],src[:,lanes.long(),steps.long()]):
                raise RuntimeError("C40 incorrect committed state")
        print("GDN40_MATCH",count,flush=True)
    return status


def _dispatch89(pools,stages,cache,steps,lanes,slots,device):
    status=torch.zeros(2,device=device,dtype=torch.int32)
    for index,(dst,src) in enumerate(zip(pools,stages,strict=True)):
        width=dst[0,0].numel()
        nt=(width+8191)//8192
        _commit40[(36*nt,)](dst,src,cache,steps,lanes,status,index,slots,src.shape[1],width,nt,8192)
    return status
