"""D4 BF16 residual injection. Keep the catalog FP32 sigmoid and separate product rounding."""
import torch
import triton
import triton.language as tl


@triton.jit
def _inject38(X, B, G, Y, K: tl.constexpr, N: tl.constexpr):
    pid=tl.program_id(0)
    unit=pid//N
    row=unit//4
    col=(pid%N)*K+tl.arange(0,K)
    gate=tl.load(G+unit)
    base=tl.load(X+unit*2560+col,mask=col<2560,other=0.).to(tl.float32)
    block=tl.load(B+row*2560+col,mask=col<2560,other=0.).to(tl.float32)
    scaled=block*gate
    tl.store(Y+unit*2560+col,(base+scaled).to(tl.bfloat16),mask=col<2560)


def combine38(x,b,g,weights=None):
    if (x.shape!=(4,10240) or b.shape!=(4,2560) or g.shape!=(4,4)
            or x.dtype!=torch.bfloat16 or b.dtype!=x.dtype or g.dtype not in (x.dtype,torch.float32)
            or not x.is_contiguous() or not b.is_contiguous()
            or not x.device==b.device==g.device):
        raise RuntimeError("GDN38 invalid HC layout")
    if weights is None:
        weights=(2*(g.float()/4).sigmoid()).contiguous()
    elif (weights.shape!=g.shape or weights.dtype!=torch.float32 or not weights.is_contiguous()
          or weights.device!=g.device):
        raise RuntimeError("GM96 injection weights")
    out=torch.empty_like(x)
    _inject38[(32,)](x,b,weights,out,2048,2,enable_fp_fusion=False)
    return out



def inject39(x,b,g):
    # Retain the same two-part 2560-wide tile and FP32 sigmoid as combine38.
    n=x.shape[0]
    if (n not in (1,4) or x.shape!=(n,10240) or b.shape!=(n,2560) or g.shape!=(n,4)
            or x.dtype!=torch.bfloat16 or b.dtype!=x.dtype or g.dtype not in (x.dtype,torch.float32)
            or not x.is_contiguous() or not b.is_contiguous()
            or not x.device==b.device==g.device):
        raise RuntimeError("MTP39 invalid HC layout")
    weights=(2*(g.float()/4).sigmoid()).contiguous()
    out=torch.empty_like(x)
    _inject38[(n*8,)](x,b,weights,out,2048,2,enable_fp_fusion=False)
    return out


@triton.jit
def _square77(X,S):
    j=tl.program_id(0)*512+tl.arange(0,512)
    f=tl.load(X+j).to(tl.float32)
    tl.store(S+j,f*f)


@triton.jit
def _apply77(X,I,W,Y,G:tl.constexpr,T:tl.constexpr):
    pid=tl.program_id(0)
    j=pid*512+tl.arange(0,512)
    v=tl.load(X+j).to(tl.float32)
    inv=tl.load(I+pid//G)
    gamma=tl.load(W+(pid%T)*512+tl.arange(0,512))
    tl.store(Y+j,((v*inv)*gamma).to(tl.bfloat16))


def norm77(x,scale,eps,groups):
    n,width=x.shape
    if (n not in (1,4) or (width,groups) not in ((2560,1),(10240,1),(10240,4))
            or x.dtype!=torch.bfloat16 or scale.dtype!=torch.float32 or scale.shape!=(width,)
            or not x.is_contiguous() or not scale.is_contiguous() or x.device!=scale.device):
        raise RuntimeError('MT77 invalid RMS layout')
    shape=(n,groups,width//groups) if groups==4 else (n,width)
    squares=torch.empty(shape,dtype=torch.float32,device=x.device)
    grid=(x.numel()//512,)
    _square77[grid](x,squares,enable_fp_fusion=False)
    inv=(squares.mean(dim=-1,keepdim=True)+eps).rsqrt()
    output=torch.empty_like(x)
    _apply77[grid](x,inv,scale,output,width//groups//512,width//512,enable_fp_fusion=False)
    return output


@triton.jit
def _gate77(X,P,Y):
    pid=tl.program_id(0)
    j=(pid//5)*10240+(pid%5)*512+tl.arange(0,512)
    a=tl.load(X+j).to(tl.float32)*tl.load(P+j)
    b=tl.load(X+j+2560).to(tl.float32)*tl.load(P+j+2560)
    c=tl.load(X+j+5120).to(tl.float32)*tl.load(P+j+5120)
    d=tl.load(X+j+7680).to(tl.float32)*tl.load(P+j+7680)
    tl.store(Y+pid*512+tl.arange(0,512),((((a+b)+c)+d)*0.25).to(tl.bfloat16))


def gate77(x,p):
    n=x.size(0)
    if (n not in (1,4) or x.shape!=(n,10240) or p.shape!=x.shape or p.dtype!=torch.float32
            or x.dtype!=torch.bfloat16 or x.device!=p.device or not x.is_contiguous() or not p.is_contiguous()):
        raise RuntimeError('MT77 invalid gate layout')
    dst=x.new_empty((n,2560))
    _gate77[(5*n,)](x,p,dst,enable_fp_fusion=False)
    return dst


def probe77(owner,device):
    import torch.distributed as dist
    gen=torch.Generator(device='cpu').manual_seed(77)
    flags=[]
    for n in (1,4):
        data=torch.randn(12,n,10240,dtype=torch.float32,device='cpu',generator=gen)
        data[0].zero_()
        data[1,:,5120:]=-data[1,:,:5120]
        data[2,:,::2]*=125.
        samples=data.bfloat16().to(device)
        probabilities=data.roll(1,0).to(device).sigmoid()
        for x,p in zip(samples.unbind(0),probabilities.unbind(0),strict=True):
            expected=(x.float()*p).unflatten(-1,(4,2560)).mean(-2).bfloat16()
            flags.append((gate77(x,p)!=expected).any())
    failed=torch.stack(flags).any().int().reshape(1)
    dist.all_reduce(failed,group=owner.expert_group.device_group)
    enabled=not bool(failed.item())
    print('MT77_READY',owner.expert_group.rank,int(enabled),flush=True)
    return enabled


@triton.jit
def _join79(Down, Scale, Raw, Shared, Row, ACTIVE:tl.constexpr):
    col=tl.program_id(0)*256+tl.arange(0,256)
    d=tl.load(Down+col)
    s=tl.load(Scale)
    value=d*s
    # Preserve the actual FP32 shared row for the original graph and
    # replica audits. Inactive ranks have no defined raw MoE output.
    tl.store(Shared+col,value)
    if ACTIVE:
        routed=tl.load(Raw+col).to(tl.float32)
        tl.store(Row+col,(routed+value).to(tl.bfloat16))
    else:
        tl.store(Row+col,tl.full((256,),0,tl.bfloat16))


def join79(down,scale,raw,rank):
    if (rank not in range(8) or down.shape!=(1,2560) or down.dtype!=torch.float32
            or scale.shape!=(1,1) or scale.dtype!=torch.float32
            or raw.shape!=down.shape or raw.dtype!=torch.bfloat16
            or any(not x.is_contiguous() or x.device!=raw.device for x in (down,scale,raw))):
        raise RuntimeError("GN79 invalid merge layout")
    shared=torch.empty_like(down)
    row=torch.empty_like(raw)
    _join79[(10,)](down,scale,raw,shared,row,rank<4,enable_fp_fusion=False)
    return row,shared


@triton.jit
def _publish05(Finite, First, Hidden, Draft, State):
    pid=tl.program_id(0)
    cols=pid*1024+tl.arange(0,1024)
    valid=tl.load(Finite)!=0
    token=tl.load(First)
    values=tl.load(Hidden+cols)
    tl.store(State+cols,values,mask=valid & (cols<10240))
    tl.store(Draft,token,mask=valid & (pid==0))


def publish05(finite,first,hidden,draft,state):
    if (finite.dtype!=torch.bool or finite.numel()!=1 or first.shape!=(1,)
            or first.dtype!=torch.long or draft.shape!=(1,) or draft.dtype!=first.dtype
            or hidden.shape!=(1,10240) or state.shape!=hidden.shape or hidden.dtype!=torch.bfloat16
            or state.dtype!=hidden.dtype or not all(t.device==finite.device and t.is_contiguous()
            for t in (first,hidden,draft,state))):
        raise RuntimeError("DR05 invalid publication layout")
    _publish05[(10,)](finite,first,hidden,draft,state)


@triton.jit
def _guard71(X,A,B,Y,IMG:tl.constexpr):
    i=tl.arange(0,4)
    match=tl.max((tl.load(X+i)==IMG).to(tl.int32),0)
    a=(tl.load(A)==0).to(tl.int32)
    b=(tl.load(B)==0).to(tl.int32)
    tl.store(Y,match+2*a+4*b)

def guard71(x,a,b,image):
    out=x.new_empty((1,),dtype=torch.int32)
    _guard71[(1,)](x,a,b,out,int(image))
    return out


@triton.jit
def _accept76(X,P,T,K,E,L,U):
    i=tl.arange(0,4)
    score=tl.load(X+i*2)
    tok=tl.load(X+i*2+1)
    for r in tl.static_range(1,4):
        x=tl.load(X+r*8+i*2)
        win=(x>score)|((x!=x)&(score==score))
        tok=tl.where(win,tl.load(X+r*8+i*2+1),tok)
        score=tl.where(win,x,score)
    ids=tok.to(tl.int32)
    p=tl.load(P+i,mask=i<3,other=-1).to(tl.int32)
    end=tl.min(tl.where((i<3)&(ids==p),3,i),0)
    last=tl.sum(tl.where(i==end,ids,0),0)
    tl.store(T+i,ids)
    tl.store(K,end+1)
    tl.store(E,end)
    tl.store(L,last)
    tl.store(U,end*0-1)

def accept76(x,p):
    if (x.shape!=(16,2) or x.dtype!=torch.float32 or not x.is_contiguous()
            or p.numel()!=3 or p.dtype not in (torch.int64,torch.int32)
            or x.device!=p.device or not p.is_contiguous()):
        raise RuntimeError("DP76 invalid greedy input")
    out=tuple(x.new_empty(shape,dtype=torch.int64) for shape in ((1,4),(1,),(1,),(1,),(1,)))
    _accept76[(1,)](x,p,*out)
    return out
