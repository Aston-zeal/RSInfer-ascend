"""Specialized single-lane verify helpers. All live slot indices stay on device."""
import torch
import torch.nn.functional as F


def plan(device, channels, width, steps, bmm):
    # Each channel's history has width-1 old and steps new elements.
    # Flatten in (step, channel, tap) order so one gather builds all windows.
    offset = torch.arange(steps)[:, None, None]
    base = torch.arange(channels)[None, :, None] * (width - 1 + steps)
    tap = torch.arange(0 if bmm else 1, width)[None, None, :]
    indices = (offset + base + tap).flatten().to(device)
    return (indices, bmm, torch.arange(steps, dtype=torch.int32, device=device),
            torch.full((1,), steps, dtype=torch.int32, device=device),
            torch.ones(1, dtype=torch.int32, device=device))


def original(x, live, weight, slot, stage, constants):
    indices, bmm, *_ = constants
    batch, channels, steps = x.shape
    width = weight.shape[-1]
    assert batch == 1 and stage.shape[1:] == (steps, channels, width - 1)
    assert live.dtype == stage.dtype and stage[0].is_contiguous()
    history = torch.cat((live.index_select(0, slot).to(weight.dtype), x.to(weight.dtype)), -1)
    windows = history.reshape(-1).index_select(0, indices).view(steps, channels, -1)
    if bmm:
        out = torch.bmm(windows.transpose(0, 1), weight.unsqueeze(-1)).view(1, channels, steps)
        windows = windows[:, :, 1:]
    else:
        out = F.conv1d(history, weight.unsqueeze(1), groups=channels)
    stage[0].copy_(windows)
    live.index_copy_(0, slot, stage[0, -1:])
    return F.silu(out).to(x.dtype)

def cloud_plan(constants, weight, activation=0):
    # Preserve the outer five-item plan ABI used by _v2_one.
    _,bmm,slots,end,accepted=constants
    if bmm or weight.dtype!=torch.bfloat16 or weight.numel()!=2560*4 or activation not in (0,1):
        raise RuntimeError("GDN22 requires D4 BF16 TP4")
    device=weight.device
    packed=weight.reshape(2560,4).transpose(0,1).contiguous()
    # Local scratch only. RSInfer has already committed a 3-token history,
    # so accepted=1 means start at offset zero, irrespective of the last step.
    state=packed.new_zeros((5,6,2560))
    starts=torch.tensor([0,4],dtype=torch.int32,device=device)
    cache=torch.tensor([[1,2,3,4]],dtype=torch.int32,device=device)
    t=torch.arange(4)[:,None,None]
    c=torch.arange(2560)[None,:,None]
    k=torch.arange(3)[None,None,:]
    take=((t+k)*2560+c).flatten().to(device)
    # Reuse one private workspace for the two old rows and four new rows.
    # Gather converts the three old rows from channel-major to time-major.
    perm=torch.arange(2560*3).view(2560,3).T.contiguous().flatten().to(device)
    tail=packed.new_empty(6,2560)
    return ((packed,state,starts,cache,(take,perm,tail),activation),False,slots,end,accepted)


def prepare35(states,layer,packed):
    weights,state,_,_,(_,perm,tail,slot),_=packed[0]
    pools=states.bind(layer).buffers()
    live=pools["conv"]
    kept=states.verify_buffers(layer)[1]
    temporal=pools["temporal"]
    if (slot.shape!=(1,) or slot.dtype!=torch.int64 or kept.shape[1:]!=(4,12,128,128)
            or temporal.shape[1:]!=(12,128,128) or temporal.dtype!=torch.float32
            or kept.dtype!=temporal.dtype or not kept[0].is_contiguous()):
        raise RuntimeError("GDN35 invalid prefetch state")
    prior=live.index_select(0,slot).reshape(-1).index_select(0,perm).view(3,2560).to(weights.dtype)
    state[1,:3].copy_(prior)
    tail[:2].copy_(prior[1:])
    torch.index_select(temporal,0,slot,out=kept[0,:1])


def finish44(live,slot,stage,tail,take):
    windows=tail.reshape(-1).index_select(0,take).view(4,2560,3)
    stage[0].copy_(windows)
    live.index_copy_(0,slot,stage[0,-1:])


def update(x,live,weight,slot,stage,constants,defer44=False):
    if defer44 and (not isinstance(constants[0],tuple) or len(constants[0][4])!=4):
        raise RuntimeError("GDN44 missing prepared history")
    if not isinstance(constants[0],tuple):
        return original(x,live,weight,slot,stage,constants)
    from cloud_ops_turbo import cloud_causal_conv1d_update
    if (x.shape!=(1,2560,4) or x.dtype!=torch.bfloat16 or live.dtype!=stage.dtype
            or live.shape[1:]!=(2560,3) or stage.shape[1:]!=(4,2560,3) or slot.shape!=(1,)):
        raise RuntimeError("GDN22 signature changed")
    packed,state,starts,cache,take,activation=constants[0]
    tokens=x[0].transpose(0,1).contiguous()
    if len(take)==4:
        take,perm,tail,prepared=take
        if prepared is not slot:raise RuntimeError("GDN35 slot binding changed")
    else:
        take,perm,tail=take
        prior=live.index_select(0,slot).reshape(-1).index_select(0,perm).view(3,2560).to(x.dtype)
        state[1,:3].copy_(prior)
        tail[:2].copy_(prior[1:])
    tail[2:].copy_(tokens)
    if not defer44:
        finish44(live,slot,stage,tail,take)
    y=cloud_causal_conv1d_update(tokens,packed,conv_state=state,bias=None,
        query_start_loc=starts,cache_indices=cache,num_accepted_tokens=constants[4],
        activation_mode=activation,pad_slot_id=-1)
    if y.shape!=(4,2560) or y.dtype!=x.dtype:
        raise RuntimeError("GDN22 unexpected Cloud convolution output")
    if activation==0:
        y=F.silu(y)
    return y.transpose(0,1).unsqueeze(0)

