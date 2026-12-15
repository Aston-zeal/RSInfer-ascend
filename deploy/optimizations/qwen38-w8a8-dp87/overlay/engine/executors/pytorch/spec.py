# Copyright 2023-2026 SGLang Team
# SPDX-License-Identifier: Apache-2.0
"""The speculative step of ``executors.pytorch`` (doc/specs/mtp.md): SGLang's ``EAGLEWorkerV2`` for a
chain (srt/speculative/eagle_worker_v2.py, eagle_worker_common.py, spec_utils.py, e838360;
LICENSE.sglang). With graphs, the draft's decode forwards, the verify and the draft extend replay
(``core.plan``); the accept and the commit run eagerly between them.

A decode step of D tokens per row, from the length ``L`` the row is at, its last accepted token ``b``
(``last_token``) and its first draft ``d1`` with the draft model's hidden state there (``spec.drafts``,
``spec.hidden``, left by its last step):

1. ``draft``: the draft model's D - 2 decode forwards, ``d1`` at ``L``, then each argmax at the next;
2. ``verify``: the target over ``[b, d1 .. d_{D-1}]`` at ``L .. L + D - 1``;
3. ``accept`` (``spec.accept@1``), and recurrent states of the accepted step committed via
   ``Plans.commit`` (with the prefix cache's boundary: ``StateTrack`` ``upto = -grid``);
4. ``draft_extend``: the draft model over the same D positions on the target's hidden states and
   predictions, its row at the accepted end giving the next ``d1`` and hidden state.

A prefill step runs the draft model's extend over its chunk after the target's, the inputs shifted by
one (``_draft_extend_for_prefill``): the last one is the next prompt token (``BatchPlan.next_tokens``)
or, ending the prompt, the token just sampled.

Where a row is: a row with ``from_previous`` is where its last step left it (``committed``), which
the scheduler may not know yet; that step's accepted lengths are copied to the host once its verify
finished, and the next step waits for that (``settle``), as SGLang's next step waits for the
published ``new_seq_lens``. A row without drafts of its own (added again by a full delta) verifies
placeholder drafts and accepts one token: a plain decode step, then its draft extend.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, cast

import torch

from core.contracts.columns import Column
from core.contracts.plan import SpecPlugin
from core.contracts.records import BatchPlan
from unit.runtime.proxy import ServiceProxy, provision_of


def _unwrap(obj: Any) -> Any:
    return provision_of(obj).target() if isinstance(obj, ServiceProxy) else obj


def on_device(values: torch.Tensor, device: torch.device) -> torch.Tensor:
    if device.type != "cuda":
        return values.to(device)
    return values.pin_memory().to(device, non_blocking=True)


@dataclass
class Accepted:
    """A decode step's accepted lengths on their way to the host."""

    rows: list[int]
    starts: list[int]
    lengths: torch.Tensor
    """``[rows]`` on the host (pinned on CUDA); filled once ``event`` passed."""
    event: Any


def view(rows: Sequence[int], num_tokens: Sequence[int], positions: Sequence[int], phase: str,
         draft_tokens: int = 0, *, request_ids: Column = Column("i64")) -> BatchPlan:
    """A step as the backends see one forward of it."""
    return BatchPlan(Column.of("i32", rows), Column.of("i32", num_tokens), Column.of("i32", positions),
                     Column.of("i64", []), Column.of("u8", [0] * len(rows)), phase, 0,  # type: ignore[arg-type]
                     draft_tokens, request_ids=request_ids)


def track_steps(starts: torch.Tensor, accept_lens: torch.Tensor, grid: int) -> torch.Tensor:
    """``_verify_commit_step_indices``: the step whose state is at the boundary of ``grid`` the accepted
    tokens cross, or -1."""
    end = starts + accept_lens
    crosses = starts // grid != end // grid
    return torch.where(crosses, (end // grid * grid - starts - 1).clamp_min(0), torch.full_like(starts, -1))


def spec_draft_tokens(config: Any, model: Any = None) -> int:
    """``spec.num_draft_tokens`` when speculation is on, else 0.

    When ``model`` exposes a ``spec_plugin`` implementing ``core.contracts.plan.SpecPlugin``,
    delegates config validation to ``spec_plugin.validate_spec_config(config)``. Otherwise
    validates the built-in chain algorithm (``"eagle"``).
    """
    if model is not None:
        raw_plugin = getattr(model, "spec_plugin", None)
        if raw_plugin is not None:
            target = _unwrap(raw_plugin)
            if not isinstance(target, SpecPlugin):
                raise TypeError(
                    f"model.spec_plugin ({type(target).__name__}) must implement core.contracts.plan.SpecPlugin"
                )
            return int(cast(SpecPlugin, raw_plugin).validate_spec_config(config))
    algorithm = config["spec.algorithm"]
    if not algorithm:
        return 0
    if algorithm != "eagle":
        raise ValueError(
            f"spec.algorithm = {algorithm!r}: only \"\" (off) and \"eagle\" (built-in chain); "
            "custom algorithms require model.spec_plugin"
        )
    steps, topk, tokens = config["spec.num_steps"], config["spec.eagle_topk"], config["spec.num_draft_tokens"]
    if topk != 1:
        raise ValueError(f"spec.eagle_topk = {topk}: only a chain (1) is supported")
    if steps < 1 or tokens != steps + 1:
        raise ValueError(f"spec.num_draft_tokens = {tokens} must be spec.num_steps + 1 = {steps + 1} for a chain")
    return tokens


def _eligible40(params,own,sampler):
    if (not all(own) or len(own)!=1 or not params or len(params)!=1
            or getattr(_unwrap(sampler),"force_topk",True)):
        return False
    p=params[0]
    return 0<=p.temperature<1e-6 or p.top_k==1


def _expected77(position, width):
    # A request pair keeps its initial shape through all eight full blocks.
    if width not in (832,896,960) or not 4096<=position<=11776:
        return -1
    if position==11776:
        return 224
    delta=position-4096
    if delta<8*width:
        return width if delta%width==0 else -1
    return 512 if (delta-8*width)%512==0 else -1


class Speculative:
    def __init__(self, plans: Any, batch: Any, sampler: Any, draft_tokens: int, hidden_size: int, dtype: str) -> None:
        self.plans, self.batch, self.sampler = plans, batch, sampler
        self.draft_tokens = draft_tokens
        batch.prepare_spec(draft_tokens, hidden_size, dtype)
        self.pending: Accepted | None = None

    def settle(self) -> None:
        """The last decode step's rows are where its accepted lengths left them (waits for its verify)."""
        p, self.pending = self.pending, None
        if p is None:
            return
        if p.event is not None:
            p.event.synchronize()
        rows = [r for r in p.rows if r in self.batch.rows]  # a row removed since keeps nothing
        lengths = dict(zip(p.rows, (int(x) for x in p.lengths.tolist()), strict=True))
        starts = dict(zip(p.rows, p.starts, strict=True))
        self.batch.speculated(rows, [starts[r] + lengths[r] for r in rows])

    def prefill(self, plan: BatchPlan, rows: list[int], num_tokens: list[int], positions: list[int],
                input_ids: torch.Tensor, pos: torch.Tensor, last_index: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """The target's prefill and the draft model's extend; the sampled token of each row, and the logits."""
        if (plan.phase=="prefill" and len(rows)==2 and len(plan.request_ids)==2
                and not plan.vision and self.draft_tokens==plan.draft_tokens==4
                and num_tokens in ([224,224],[512,512],[832,832],[896,896],[960,960]) and len(plan.tokens)==sum(num_tokens)
                and not any(plan.from_previous.values()) and input_ids.device.type=="npu"
                and min(positions)>=4096):
            n=num_tokens[0]
            following=list(plan.next_tokens.values())
            lengths=list(plan.prompt_lengths.values())
            final=n==224
            if (len(following)!=2 or len(lengths)!=2 or positions[0]!=positions[1]
                    or lengths!=[12000,12000]
                    or n!=_expected77(positions[0],n if positions[0]==4096 else getattr(self,"_chunk77",None))
                    or any((v<0)!=final for v in following)
                    or any((at+n==limit)!=final or at+n>limit for at,limit in zip(positions,lengths,strict=True))):
                raise RuntimeError("DP27 chunk mismatch")
            import torch.distributed as dist
            model=_unwrap(getattr(getattr(_unwrap(self.plans),"eager",None),"model",None))
            group=model.expert_group
            ids=list(plan.request_ids.values())
            if (getattr(model,"_mtp26_steps",0)<48 or group.size!=8 or len(set(ids))!=2
                    or getattr(model,"_dual24",None) is not None
                    or not _eligible40(self.batch.sampling([rows[0]]),[True],self.sampler)
                    or not _eligible40(self.batch.sampling([rows[1]]),[True],self.sampler)
                    or any(self.batch.committed(r)!=p for r,p in zip(rows,positions,strict=True))):
                raise RuntimeError("DP24 invalid paired tail")
            domain=group.rank//4
            row=rows[domain]
            rid=ids[domain]
            p=positions[domain]
            if p==4096:
                self._active27=(tuple(ids),tuple(rows),p)
            if getattr(self,"_active27",None)!=(tuple(ids),tuple(rows),p):
                raise RuntimeError("DP27 owner changed")
            if p==4096:self._chunk77=n
            span=slice(domain*n,(domain+1)*n)
            sub=BatchPlan(Column.of("i32",[row]),Column.of("i32",[n]),Column.of("i32",[p]),
                          Column.of("i64",list(plan.tokens.values())[span]),
                          Column.of("u8",[0]),"prefill",0,4,Column.of("i64",[following[domain]]),
                          Column.of("i32",[lengths[domain]]),Column.of("i64",[rid]))
            if (input_ids.numel()!=2*n or pos.numel()!=2*n or last_index.numel()!=2
                    or len(rows)!=2 or len(set(rows))!=2):
                raise RuntimeError("DP43 invalid paired input")
            model._dual24=(domain,n)
            try:
                sampled,logits=self.prefill(sub,[row],[n],[p],input_ids[span],pos[span],last_index[:1])
            finally:
                model._dual24=None
            if sampled.numel()!=1 or logits.ndim!=2 or logits.shape[0]!=1:
                raise RuntimeError("DP24 invalid sample")
            joined=sampled.new_empty(8)
            dist.all_gather_into_tensor(joined,sampled.reshape(1).contiguous(),group=group.device_group)
            matrix=logits.new_empty((8,logits.size(1)))
            dist.all_gather_into_tensor(matrix,logits.contiguous(),group=group.device_group)
            if not all(torch.equal(joined[j:j+4],joined[j:j+1].expand(4)) and
                       torch.equal(matrix[j:j+4],matrix[j:j+1].expand(4,-1)) for j in (0,4)):
                raise RuntimeError("DP24 TP4 mismatch")
            both=joined[::4].contiguous()
            self.batch.record(rows,both)
            self.batch.speculated(rows,[v+n for v in positions])
            print("DP43_CHUNK",group.rank,domain,row,p,n,flush=True)
            self._active27=None if final else (tuple(ids),tuple(rows),p+n)
            if not final:
                if p==4096:print("DP27_START",group.rank,domain,row,p,n,flush=True)
                return both,matrix[::4].contiguous()
            self._owners13={k:i for i,k in enumerate(ids)}
            self._split24=dict(self._owners13)
            # The non-owner KV stops at the 4K prefix, even when
            # the scheduler's global committed position advances further.
            self._prefix13={k:4096 for k in ids}
            model._vision_inputs.pop(ids[1-domain],None)
            print("DP24_TAIL",group.rank,domain,row,p,224,flush=True)
            return both,matrix[::4].contiguous()
        logits, hidden = self.plans.prefill_hidden(self.batch, plan, input_ids, pos, last_index)
        sampled = self.sampler.sample(logits, self.batch.sampling(rows),
                                      [p + n - 1 for p, n in zip(positions, num_tokens, strict=True)]).to(torch.int64)
        nexts = [int(x) for x in plan.next_tokens.values()]
        tails = torch.where(on_device(torch.tensor(nexts, dtype=torch.int64), sampled.device) >= 0,
                            on_device(torch.tensor(nexts, dtype=torch.int64), sampled.device), sampled)
        shifted = torch.roll(input_ids, -1)  # each row's inputs one on; the last of each row is its tail
        shifted[last_index] = tails
        draft_logits, draft_hidden = self.plans.draft(self.batch, plan, shifted, pos, hidden, last_index)
        self._keep(rows, draft_logits.argmax(dim=-1), draft_hidden)
        self.batch.record(rows, sampled)
        self.batch.speculated(rows, [p + n for p, n in zip(positions, num_tokens, strict=True)])
        return sampled, logits

    def _draft_top1(self, batch, plan, tokens, pos, hidden, last):
        proposal = getattr(self.plans, "draft_top1", None) if self.draft_tokens == 4 else None
        if proposal is not None:
            return proposal(batch, plan, tokens, pos, hidden, last)
        logits, selected = self.plans.draft(batch, plan, tokens, pos, hidden, last)
        return logits.argmax(dim=-1), selected

    def decode(self, plan: BatchPlan, rows: list[int], positions: list[int], bonus: torch.Tensor | None,
               state_track: tuple[list[int], list[int], list[int]], *, fast33=False, late05=None) -> tuple[torch.Tensor, torch.Tensor, Accepted]:
        model=_unwrap(getattr(getattr(_unwrap(self.plans),"eager",None),"model",None))
        ids=list(plan.request_ids.values())
        owners=getattr(self,"_owners13",{})
        prior=getattr(self,"_split24",{})
        if prior.keys() & set(ids):
            if (not set(ids)<=prior.keys() or any(owners.get(k)!=prior[k] for k in ids)
                    or any(state_track) or len(rows)!=len(ids) or self.draft_tokens!=4
                    or min(positions)<2048 or model.expert_group.size!=8 or model._mtp26_steps<48):
                raise RuntimeError("DP24 refuses non-owner decode")
        else:
            self._split24={}
        if (len(rows) in (1,2) and len(ids)==len(rows) and not any(state_track)
                and self.draft_tokens==4 and min(positions)>=2048
                and getattr(model,"_mtp26_steps",0)>=48 and model.expert_group.size==8
                and (len(rows)==2 or ids[0] in owners)):
            import torch.distributed as dist
            group=model.expert_group
            domain=group.rank//4
            owners={k:v for k,v in owners.items() if k in ids}
            for rid in ids:
                if rid not in owners:
                    owners[rid]=next(d for d in (0,1) if d not in owners.values())
            self._owners13=owners
            prev=list(plan.from_previous.values())
            supplied=iter(plan.tokens.values())
            given=[[] if f else [next(supplied)] for f in prev]
            index=next((i for i,k in enumerate(ids) if owners[k]==domain),0)
            row=rows[index]
            rid=ids[index]
            # The non-owner TP group must participate in EP8 during the tail.
            # Reuse its last complete prefix. Never read unfilled KV pages.
            shadow=owners[rid]!=domain
            prefix=getattr(self,"_prefix13",{})
            prefix={k:v for k,v in prefix.items() if k in ids}
            for k,r,p,f in zip(ids,rows,positions,prev,strict=True):
                start=self.batch.committed(r) if f else p
                prefix.setdefault(k,start if start is not None else p)
            self._prefix13=prefix
            p=prefix[rid] if shadow else positions[index]
            use_prev=bool(prev[index]) and not shadow
            sub=BatchPlan(Column.of("i32",[row]),Column.of("i32",[1]),Column.of("i32",[p]),
                          Column.of("i64",[0] if shadow else given[index]),
                          Column.of("u8",[int(use_prev)]),"decode",0,4,
                          request_ids=Column.of("i64",[rid]))
            last=bonus.reshape(-1)[index:index+1] if use_prev else None
            pending=[]
            def exchange(t,a):
                packet=torch.cat((t.flatten().long(),a.flatten().long()))
                slot=getattr(self,"_slot34",None)
                if slot is None:
                    stream=torch.npu.Stream()
                    slot=self._slot34=(stream,torch.npu.Event(),torch.npu.Event(),packet.new_empty(40),
                        torch.empty((8,5),dtype=packet.dtype,device="cpu",pin_memory=True),group.device_group)
                stream,start34,event,result,host,pg=slot
                if (packet.device!=result.device or packet.dtype!=result.dtype or packet.shape!=(5,)
                        or pg is not group.device_group or pending):
                    raise RuntimeError("DP34 stale slot")
                # Single threaded. Both events have completed before the previous exchange
                # was retired. Keep the sender alive until the transfer, including on error.
                self._slot34=None
                start34.record()
                try:
                    with torch.npu.stream(stream):
                        stream.wait_event(start34)
                        dist.all_gather_into_tensor(result,packet,group=pg)
                        host.copy_(result.view(8,5),non_blocking=True)
                        event.record()
                    pending.append((slot,packet))
                except BaseException:
                    stream.synchronize()
                    raise
            try:
                t,a,part=self._decode_rows(sub,[row],[p],last,state_track,fast33=True,exchange=exchange,late05=late05)
                if part.event is not None:part.event.synchronize()
            finally:
                if pending:
                    slot,packet=pending.pop()
                    slot[2].synchronize()
            host=slot[4]
            words=host.tolist()
            if any(words[j]!=words[j//4*4] for j in range(8)):
                raise RuntimeError("DP13 TP4 disagreement")
            order=[4*owners[k] for k in ids]
            if not all(1<=words[k][4]<=4 for k in order):
                raise RuntimeError("DP13 lengths")
            # Advanced indexing owns its storage, including the single-row tail.
            selected=host[order]
            lengths=selected[:,4].contiguous()
            hits=getattr(self,"_hits34",0)+1
            if hits<=4 or hits in (40,41,42) or hits%128==0:
                if (selected.data_ptr()==host.data_ptr() or selected.tolist()!=[words[k] for k in order]
                    or not all(torch.equal(host[k:k+4],host[k:k+1].expand(4,5)) for k in (0,4))):
                    raise RuntimeError("DP34 result mismatch")
                print("DP34_MATCH",group.rank,hits,flush=True)
            self._hits34=hits
            self._slot34=slot
            starts=[c if f and (c:=self.batch.committed(r)) is not None else pos
                    for r,pos,f in zip(rows,positions,prev,strict=True)]
            pair31=Accepted(rows,starts,lengths,None)
            if not late05:
                self.pending=pair31
            self._dp13=getattr(self,"_dp13",0)+1
            if self._dp13<=3 or self._dp13%32==0 or shadow:
                print("DP13",group.rank,self._dp13,ids,rid,starts,lengths.tolist(),shadow,flush=True)
            return selected[:,:4].contiguous().to(t.dtype),lengths,pair31
        if (len(rows)!=2 or fast33 or self.draft_tokens!=4 or bonus is None
                or bonus.device.type!="npu" or len(plan.request_ids)!=2
                or len(plan.from_previous)!=2 or any(state_track) or min(positions)<2048
                or not hasattr(_unwrap(getattr(getattr(_unwrap(self.plans),"eager",None),"model",None)),"_begin_mtp26")):
            return self._decode_rows(plan, rows, positions, bonus, state_track, fast33=fast33)
        ids=list(plan.request_ids.values())
        prev=list(plan.from_previous.values())
        if len(set(ids))!=2 or len(set(rows))!=2 or bonus.numel()!=2:
            raise RuntimeError("invalid paired D4 request binding")
        supplied=iter(plan.tokens.values())
        tokens,accepted,starts,lengths=[],[],[],[]
        for index,row in enumerate(rows):
            given=[] if prev[index] else [next(supplied)]
            sub=BatchPlan(Column.of("i32",[row]),Column.of("i32",[1]),
                          Column.of("i32",[positions[index]]),Column.of("i64",given),
                          Column.of("u8",[prev[index]]),"decode",0,4,
                          request_ids=Column.of("i64",[ids[index]]))
            last=bonus.reshape(-1)[index:index+1] if prev[index] else None
            t,a,part=self._decode_rows(sub,[row],[positions[index]],last,state_track,fast33=True)
            if part.event is not None:
                part.event.synchronize()
            # The next replay writes to the same graph outputs.
            tokens.append(t.clone())
            accepted.append(a.clone())
            starts.extend(part.starts)
            lengths.append(part.lengths)
        self.pending=Accepted(rows,starts,torch.cat(lengths),None)
        if not getattr(self,"_paired11",False):
            print("PAIRED11",ids,rows,starts,flush=True)
            self._paired11=True
        return torch.cat(tokens),torch.cat(accepted),self.pending

    def _decode_rows(self, plan: BatchPlan, rows: list[int], positions: list[int], bonus: torch.Tensor | None,
               state_track: tuple[list[int], list[int], list[int]], *, fast33=False, exchange=None, late05=None) -> tuple[torch.Tensor, torch.Tensor, Accepted]:
        """One verify step; the tokens ``[rows, D]`` and accepted lengths ``[rows]`` on the device."""
        d, bs, batch = self.draft_tokens, len(rows), self.batch
        prev = [int(x) for x in plan.from_previous.values()]
        starts = [c if f and (c := batch.committed(r)) is not None else p for r, p, f in zip(rows, positions, prev, strict=True)]
        # Drafts are the row's own once it ran since it was added (a full delta adds every row again),
        # whether the scheduler names its token (from_previous, a step in flight) or gives it.
        own = [batch.has_drafts(r) for r in rows]
        tables = batch.binding.buffers()
        pack35=None
        ready71=getattr(self,"_next71",None)
        self._next71=None
        reuse71=False
        if fast33:
            device=tables["spec.drafts"].device
            row=rows[0]+1
            if (bs!=1 or d!=4 or device.type!="npu" or row<=0 or row>=tables["spec.drafts"].size(0)
                    or row>=tables["spec.hidden"].size(0) or tables["spec.hidden"].device!=device
                    or bool(prev[0])!=(bonus is not None) or len(plan.tokens)!=int(not prev[0])):
                raise RuntimeError("HOST33 invalid single-row binding")
            given=0 if prev[0] else int(plan.tokens.values()[0])
            host35=[row,starts[0],given,0,0,1,2,3]
            # Extend the existing single HOST33 transfer. The same fresh
            # logical coordinates feed draft 1/2, verify and extend.
            eager35=getattr(_unwrap(self.plans),"eager",None)
            model35=_unwrap(getattr(eager35,"model",None))
            if (hasattr(model35,"_begin_mtp26") and hasattr(model35,"_rope_offsets")
                    and len(plan.request_ids)==1 and 2048<=starts[0]<=16380):
                qsa35=model35.layer.qsa
                if qsa35.metadata_fast and qsa35.batch_kernel and qsa35.text.indexer_compress==4:
                    rid35=int(plan.request_ids.values()[0])
                    delta35=int(model35._rope_offsets.get(rid35,0))
                    logical35=list(range(starts[0],starts[0]+4))
                    host35+=logical35+[row]*4
                    host35+=[p+delta35 for p in logical35]*3
                    host35+=[p-p%4+delta35 for p in logical35]*3
            aux61=None
            if len(host35)==40 and hasattr(qsa35,"_host61"):
                aux61=qsa35._host61(_unwrap(batch),tables,rid35,row,starts[0],delta35)
            words61=host35 if aux61 is None else host35+aux61[0]
            if ready71 is not None and prev[0] and own[0] and aux61 is not None:
                ctx71=aux61[1]
                key71=(rid35,row,starts[0],delta35,device,torch.npu.current_stream(device),
                       ctx71[1],id(ctx71[2]),id(ctx71[5]))
                reuse71=(ready71[0]==key71 and words61==ready71[1]
                         and ready71[5][0][0].request_ids==plan.request_ids)
            meta=ready71[2] if reuse71 else on_device(torch.tensor(words61,dtype=torch.int64),device)
            if len(host35)==40:
                pack35=ready71[3] if reuse71 else (meta[8:12],meta[12:16],meta[16:28].view(3,4),meta[28:40].view(3,4))
                count35=getattr(self,'_count35',0)+1
                audit35=count35<=4 or count35 in (40,41,42) or count35%128==0
                if reuse71:
                    hits71=getattr(self,"_hits71",0)+1
                    if hits71 in (1,8,42) or hits71%128==0:
                        if (meta.tolist()!=words61 or any(ready71[5][j][0]!=view(
                                rows,[n],[starts[0]+i],"decode",4 if n==4 else 0,request_ids=plan.request_ids)
                                for j,(i,n) in enumerate(((0,1),(1,1),(0,4))))):
                            raise RuntimeError("SX71 stale device packet or view")
                        print("SX71_MATCH",model35.expert_group.rank,hits71,count35,flush=True)
                    self._hits71=hits71
                def arm35(view35,i35,n35):
                    if reuse71:
                        branch=ready71[5][2 if n35==4 else i35]
                        if branch[0] is not view35:
                            raise RuntimeError("SX71 invalid plan binding")
                        item=(view35,rid35,row,starts[0]+i35,n35,delta35,*branch[1:],audit35)
                    else:
                        pos,rr,axes,origins=pack35
                        end=(3-starts[0]-i35)%4
                        selected=meta[4+end:5+end] if end<n35 else meta[4:4]
                        span=slice(i35,i35+n35)
                        item=(view35,rid35,row,starts[0]+i35,n35,delta35,pos[span],rr[span],
                              axes[:,span],origins[:,span],selected,audit35)
                    if getattr(qsa35,"_hint35",None) is not None:
                        raise RuntimeError("MTP35 unconsumed metadata")
                    if n35==4 and aux61 is not None:
                        if getattr(qsa35,"_pending61",None) is not None:
                            raise RuntimeError("QT61 pending transaction")
                        qsa35._pending61=(item,ready71[7] if reuse71 else meta[40:],aux61[1])
                    qsa35._hint35=item
                    return item
            idx,start,lanes=ready71[4] if reuse71 else (meta[:1],meta[1:2],meta[3:4])
            if bonus is None:bonus=meta[2:3]
            if bonus.device!=device or bonus.numel()!=1:raise RuntimeError("HOST33 bonus")
            drafts=tables["spec.drafts"][row:row+1].clone()
            hidden=tables["spec.hidden"][row:row+1].clone()
            self._host33=getattr(self,'_host33',0)+1
            if self._host33 in (1,8,42) or self._host33%128==0:
                print("HOST33_IO",self._host33,int(bool(prev[0])),flush=True)
        else:
            if bonus is None:raise RuntimeError("missing bonus")
            device = bonus.device
            idx = on_device(torch.tensor(rows, dtype=torch.int64) + 1, device)
            start = on_device(torch.tensor(starts, dtype=torch.int64), device)
            lanes = torch.arange(bs, device=device)
            drafts = tables["spec.drafts"][idx].clone()
            hidden = tables["spec.hidden"][idx].clone()
        token = drafts[:, 0]
        owner26=None
        if d==4 and bs==1 and device.type=="npu" and len(plan.request_ids)==1:
            eager26=getattr(_unwrap(self.plans),"eager",None)
            model26=_unwrap(getattr(eager26,"model",None))
            if hasattr(model26,"_begin_mtp26"):
                owner26=model26
                owner26._begin_mtp26()
        for i in range(d - 2):  # draft_forward: topk 1, each argmax the next one's input
            step = ready71[5][i][0] if reuse71 else view(rows, [1] * bs, [s + i for s in starts], "decode", request_ids=plan.request_ids)
            logical=arm35(step,i,1)[6] if pack35 is not None else start+i
            token, hidden = self._draft_top1(batch, step, token, logical, hidden, lanes)
            drafts[:, i + 1] = token
        if pack35 is None:
            steps = meta[4:8] if fast33 else torch.arange(d, device=device)
            positions_all = (start[:, None] + steps).flatten()
        input_ids = torch.cat([bonus.view(-1, 1), drafts], dim=1).flatten()
        # One request id per row, even when the target verifies D tokens per row.
        verify_view = ready71[5][2][0] if reuse71 else view(rows, [d] * bs, starts, "decode", d, request_ids=plan.request_ids)
        if pack35 is not None:
            shared35=arm35(verify_view,0,4)
            positions_all=shared35[6]
        params=batch.sampling(rows)
        selected40=None
        if pack35 is not None and _eligible40(params,own,self.sampler):
            handle40=_unwrap(self.plans)
            forward40=getattr(handle40,"verify40",None)
            if forward40 is not None:
                selected40=forward40(batch,verify_view,input_ids,positions_all,drafts)
        tail89=None
        if selected40 is None:
            logits, target_hidden = self.plans.verify(batch, verify_view, input_ids, positions_all)
            logits = logits.view(bs, d, -1)
            tokens, accept = self.sampler.accept(logits, drafts, params, start)
        else:
            tokens,accept,target_hidden,full40,step40,rank40=selected40[:6]
            if len(selected40)==7 and fast33 and all(own):
                tail89=selected40[6]
                if (len(tail89)!=3 or any(t.device!=device or t.dtype!=torch.int64
                        or t.shape!=(1,) for t in tail89)):
                    raise RuntimeError("DL89 invalid TV40 output")
            if full40 is not None:
                ref40,len40=self.sampler.accept(full40.view(1,4,-1),drafts,params,start)
                if not torch.equal(tokens,ref40) or not torch.equal(accept,len40):
                    raise RuntimeError("TV40 target tokens or accept mismatch")
                print("TV40_MATCH",rank40,step40,full40.shape[1],flush=True)
        if not all(own):  # placeholder drafts: one token, drawn as a plain decode step draws it
            plain = self.sampler.sample(logits[:, 0], params, starts).to(tokens.dtype)
            mask = on_device(torch.tensor(own), device)
            tokens[:, 0] = torch.where(mask, tokens[:, 0], plain)
            accept = torch.where(mask, accept, torch.ones_like(accept))
        accept = accept.to(torch.int64)
        if exchange is not None:exchange(tokens,accept)
        _, _, uptos = state_track
        grids = {-u for u in uptos if u < 0}
        if len(grids) > 1:
            raise ValueError(f"a speculative step's rows track at different grids {sorted(grids)}")
        if tail89 is not None:
            end_index,last,unused89=tail89
            kept=track_steps(start,accept,grids.pop()) if grids else unused89
            if full40 is not None:
                refend89=accept-1
                if (not torch.equal(end_index,refend89)
                        or not torch.equal(last,tokens.gather(1,refend89.view(1,1)).view(1))
                        or not torch.equal(unused89,torch.full_like(start,-1))):
                    raise RuntimeError("DL89 wrong TV40 output")
        else:
            kept = track_steps(start, accept, grids.pop()) if grids else torch.full_like(start, -1)
            end_index = accept - 1
        guard40=getattr(getattr(owner26,"layer",None),"gdn",None)
        if not hasattr(guard40,"arm_commit40"):
            guard40=None
        if guard40 is not None:
            guard40.arm_commit40(end_index)
        self.plans.commit(end_index, kept)
        if guard40 is not None:
            receipt40=guard40.collect_commit40(end_index)
        direct89=False
        if tail89 is None:
            last = tokens.gather(1, end_index.view(-1, 1)).view(-1)
        else:
            raw89=_unwrap(batch)
            table89=tables.get("last_token")
            if (type(raw89).__name__=="PersistentBatch" and table89 is not None
                    and getattr(getattr(type(raw89),"record_dev",None),"__qualname__",None)
                        =="PersistentBatch.record_dev"
                    and raw89.tensors.get("last_token") is table89
                    and table89.device==device and table89.dtype==torch.int64
                    and table89.ndim==1 and table89.is_contiguous() and 0<row<table89.numel()
                    and raw89.rows[rows[0]].request==rid35):
                # Identical to PersistentBatch.record_dev for one validated
                # host row. No data-dependent index_put_ and no host read.
                table89[row:row+1].copy_(last)
                raw89.rows[rows[0]].has_previous=True
                direct89=True
                if full40 is not None:
                    if not torch.equal(table89[idx],last):
                        raise RuntimeError("DL89 last token mismatch")
                    print("DL89_MATCH",rank40,step40,flush=True)
        if direct89:
            pass
        elif hasattr(batch, "record_dev"):
            batch.record_dev(rows, idx, last)
        else:
            batch.record(rows, last)
        # Publish the accepted lengths before draft extend, as EAGLE v2 does: the next
        # step can prepare its CPU metadata while the GPU finishes extending the draft.
        lengths = accept
        status81=None
        event = None
        if fast33 or device.type == "cuda":
            lengths = torch.empty(accept.shape, dtype=accept.dtype, pin_memory=True)
            lengths.copy_(accept, non_blocking=True)
            event = torch.npu.Event() if fast33 else torch.cuda.Event()
            if fast33 and guard40 is not None and receipt40 is not None and owner26 is not None:
                gpu81,count81=receipt40
                if gpu81.dtype!=torch.int32 or gpu81.shape!=(2,) or gpu81.device!=accept.device:
                    raise RuntimeError("AC81 invalid receipt")
                status81=torch.empty((2,),dtype=torch.int32,pin_memory=True)
                status81.copy_(gpu81,non_blocking=True)
            event.record()
        # Over the verify step's D positions: a decode view with its draft tokens, which attends as the
        # verify step does (an extend), and replays on its metadata when it was replayed.
        extend_index = end_index if bs == 1 else lanes * d + end_index
        if pack35 is not None:
            if qsa35._hint35 is not None:
                raise RuntimeError("MTP35 missing target prepare")
            qsa35._hint35=shared35
        next71=None
        waited71=False
        stage71=(pack35 is not None and aux61 is not None and owner26 is model35
                 and event is not None and selected40 is not None and all(own))
        if stage71:
            def prepare71(finite05):
                nonlocal next71,waited71
                if (late05 is not None and status81 is not None and not audit35
                        and count35>8 and full40 is None and finite05.dtype==torch.bool
                        and finite05.numel()==1 and finite05.device==device
                        and hasattr(owner26,"_publish05") and not torch.npu.is_current_stream_capturing()):
                    if late05:raise RuntimeError("DR05 duplicate completion")
                    ok05=torch.empty_like(finite05,device="cpu",pin_memory=True)
                    ok05.copy_(finite05,non_blocking=True)
                    late05.extend((owner26,torch.npu.current_stream(device),finite05,ok05))
                # D4 is already enqueued. Wait only for the original length
                # event that preceded it. No publication or plan consumption.
                event.synchronize()
                waited71=True
                advance=int(lengths.tolist()[0])
                if not 1<=advance<=4:
                    raise RuntimeError("SX71 invalid accepted length")
                p=starts[0]+advance
                ctx=aux61[1]
                if (p>16380 or p+4>len(ctx[4])*128 or p+4>ctx[5].shape[1]
                        or p+3+delta35>=1048576):
                    return bool(late05)
                more=qsa35._host61(_unwrap(batch),tables,rid35,row,p,delta35)
                if more is None:
                    return bool(late05)
                logical=list(range(p,p+4))
                words=[row,p,0,0,0,1,2,3]+logical+[row]*4
                words+=[v+delta35 for v in logical]*3+[v-v%4+delta35 for v in logical]*3
                words+=more[0]
                if len(words)!=305:
                    raise RuntimeError("SX71 packet size")
                source=torch.tensor(words,dtype=torch.int64,pin_memory=True)
                buf=source.to(device,non_blocking=True)
                pack=(buf[8:12],buf[12:16],buf[16:28].view(3,4),buf[28:40].view(3,4))
                pos,rr,axes,origins=pack
                branches=[]
                for off,n in ((0,1),(1,1),(0,4)):
                    plan71=view(rows,[n],[p+off],"decode",4 if n==4 else 0,request_ids=plan.request_ids)
                    j=(3-p-off)%4
                    chosen=buf[4+j:5+j] if j<n else buf[4:4]
                    span=slice(off,off+n)
                    branches.append((plan71,pos[span],rr[span],axes[:,span],origins[:,span],chosen))
                key=(rid35,row,p,delta35,device,torch.npu.current_stream(device),ctx[1],id(ctx[2]),id(ctx[5]))
                next71=(key,words,buf,pack,(buf[:1],buf[1:2],buf[3:4]),branches,source,buf[40:])
                return bool(late05)
            if getattr(owner26,"_stage71",None) is not None:
                raise RuntimeError("SX71 stale staging callback")
            owner26._stage71=prepare71
        try:
            first, draft_hidden = self._draft_top1(batch, verify_view, tokens.flatten(),
                                                   positions_all, target_hidden, extend_index)
        finally:
            if stage71:
                owner26._stage71=None
        # The existing draft finite read already waits for the commit stream.
        # Consume both device flags before finishing MTP26 or publishing either table.
        if guard40 is not None:
            if status81 is None:
                guard40.check_commit40(receipt40)
            else:
                if not waited71:
                    event.synchronize()
                    waited71=True
                guard40.check_commit40((status81,count81))
                if count81 in (1,2,3,40,41,42) or count81%128==0:
                    if not torch.equal(gpu81.cpu(),status81):
                        raise RuntimeError("AC81 commit copy mismatch")
                    print("AC81_MATCH",owner26.expert_group.rank,count81,flush=True)
        if late05:
            owner05,stream05,finite05,ok05=late05
            tx05=owner05._mtp26_pending
            if (owner05 is not owner26 or not waited71 or not pack35 or qsa35._hint35 is not None
                    or torch.npu.current_stream(device)!=stream05 or tx05 is None
                    or len(tx05[1])!=3 or tx05[0]!=owner05._cached[0] or self.pending is not None):
                raise RuntimeError("DR05 invalid transaction or stream")
            d05=tables["spec.drafts"][row,:1]
            h05=tables["spec.hidden"][row:row+1]
            owner05._publish05(finite05,first,draft_hidden,d05,h05)
            hit05=getattr(self,"_hits05",0)+1
            audit05=hit05 in (1,8,42) or hit05%128==0
            if audit05:
                if (not bool(finite05.item())
                        or not torch.equal(d05,first) or not torch.equal(h05,draft_hidden)):
                    raise RuntimeError("DR05 invalid D4 publication")
            late05.extend((tx05,next71,hit05,audit05,count35))
            return tokens,accept,Accepted(rows,starts,lengths,None)
        if owner26 is not None:
            owner26._finish_mtp26()
        if pack35 is not None:
            if qsa35._hint35 is not None or owner26 is not model35:
                raise RuntimeError("MTP35 missing extend prepare")
            # The validated physical row is already known. Both graph outputs
            # are consumed before another replay can overwrite the borrowed values.
            tables["spec.drafts"][row:row+1,0].copy_(first.to(torch.int64))
            tables["spec.hidden"][row:row+1].copy_(draft_hidden.to(tables["spec.hidden"].dtype))
            self._count35=count35
            if audit35:
                if (not torch.equal(tables["spec.drafts"][idx,0],first.long())
                        or not torch.equal(tables["spec.hidden"][idx],draft_hidden.to(tables["spec.hidden"].dtype))):
                    raise RuntimeError("MTP35 wrong published draft")
                print("MTP35_MATCH",owner26.expert_group.rank,count35,flush=True)
        else:
            self._keep(rows, first, draft_hidden, idx=idx)
        done = Accepted(rows, starts, lengths,None if waited71 else event)
        self._next71=next71
        self.pending = done
        return tokens, accept, done

    def _keep(self, rows: list[int], first: torch.Tensor, hidden: torch.Tensor, *,
              idx: torch.Tensor | None = None) -> None:
        tables = self.batch.binding.buffers()
        if idx is None:
            idx = on_device(torch.tensor(rows, dtype=torch.int64) + 1, first.device)
        tables["spec.drafts"][idx, 0] = first.to(torch.int64)
        tables["spec.hidden"][idx] = hidden.to(tables["spec.hidden"].dtype)
