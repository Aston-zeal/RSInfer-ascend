"""Qwen4Exp PLE layer with request-aware hashing and speculative state commit."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping

import torch


@dataclass
class PleMetadata:
    slots: torch.Tensor
    starts: torch.Tensor
    initial: torch.Tensor
    lengths: list[int]
    decode: bool
    verify: int
    track_slots: torch.Tensor
    tokens: torch.Tensor | None = None
    base_context: torch.Tensor | None = None
    conv_pool: torch.Tensor | None = None
    context_pool: torch.Tensor | None = None
    untracked: bool = False
    lease54: Any = None
    upload66: Any = None


class PleLayer:
    def __init__(self, kernels: Any, store: Any, text: Any, *, draft_tokens: int) -> None:
        self.kernels, self.store, self.text = kernels, store, text
        self.draft_tokens = draft_tokens
        self.host_table: Any = None
        """The host-resident ngram table (``PleHostTable``), set after the weights load: its
        rows are gathered on the host and only the gathered rows cross to the device."""
        self.metadata: PleMetadata | None = None

    @staticmethod
    def context_base(context: torch.Tensor, initial: torch.Tensor, eos: int) -> torch.Tensor:
        """The n-gram context a request starts from when it has no history: EOS.

        The reference ``Qwen4ExpModelState`` fills a fresh request's ngram context with
        ``eos_token_id`` and only then appends its own tokens (``nvidia/model_state.py``:
        ``ngram_context.fill_(eos)`` / the last ``ngram_size - 1`` ids of ``all_token_ids``).
        The pool's unused slots are zeros, so a request without history must have its context
        replaced before hashing; otherwise the first tokens hash with a zero history and every
        one of their 16 head ids differs from the reference.
        """
        fresh = (~initial).view(-1, *([1] * (context.dim() - 1)))
        return torch.where(fresh, torch.full_like(context, int(eos)), context)

    def prepare(self, batch: Any, plan: Any, key: Any) -> None:
        if not self.text.ple_layer_ids:
            # A layer subset without the PLE layer (serve --layers 1) has no PLE state, so the
            # batch carries no slot mapping and this layer never runs; skipping is the only
            # correct behaviour there.
            self.metadata = None
            return
        buffers = batch.binding.buffers()
        if "slots.qwen4exp.ple" not in buffers:
            raise RuntimeError(
                "the config declares PLE layer(s) "
                f"{list(self.text.ple_layer_ids)} but the batch has no 'slots.qwen4exp.ple' "
                "mapping: the PLE state unit did not declare its slots")
        rows = [int(v) for v in plan.rows.values()]
        counts = [int(v) for v in plan.num_tokens.values()]
        starts = [int(v) for v in plan.positions.values()]
        mapping = buffers["slots.qwen4exp.ple"]
        device = mapping.device
        track_rows, track_dst, _ = batch.track("qwen4exp.ple")
        by_row = {r: d for r, d in zip(track_rows, track_dst, strict=True)}
        probe44=(device.type=="npu" and not by_row and plan.phase=="decode" and plan.draft_tokens==4
                 and not getattr(key,"bucket",0) and len(rows)==len(starts)==len(plan.request_ids)==1
                 and counts==[4] and starts[0]>0 and mapping.ndim==1 and 0<=rows[0]<mapping.shape[0]-1
                 and mapping.dtype in (torch.int32,torch.int64) and not torch.npu.is_current_stream_capturing())
        if probe44:
            static44=getattr(self,"_md44_static",None)
            if static44 is None or static44[0].device!=device:
                self._md44_static=static44=(torch.tensor([0,4,0],dtype=torch.long,device=device),
                                           torch.ones(1,dtype=torch.bool,device=device))
            # Never retain an alias to the mutable slot table across a state change.
            row44=rows[0]+1
            row_slot=mapping[row44:row44+1].to(dtype=torch.long,copy=True)
            packet=static44[0].clone()
            result=PleMetadata(row_slot,packet[:2],static44[1].clone(),counts,False,4,packet[2:],untracked=True)
            self._md44_count=count44=getattr(self,"_md44_count",0)+1
            if count44 not in (1,2,3,40,41,42) and count44%128:
                self.metadata=result
                return
        row_index = torch.tensor(rows, device=device, dtype=torch.long) + 1
        slots = mapping[row_index].long()
        track = torch.tensor([by_row.get(r, -1) + 1 for r in rows], device=device, dtype=torch.long)
        self.metadata = PleMetadata(
            slots,
            torch.cat((torch.zeros(1, device=device, dtype=torch.long),
                       torch.cumsum(torch.tensor(counts, device=device), 0))),
            torch.tensor([v > 0 for v in starts], device=device, dtype=torch.bool),
            counts,
            plan.phase == "decode" and not plan.draft_tokens,
            int(plan.draft_tokens) if plan.phase == "decode" else 0,
            track, untracked=not by_row,
        )
        if probe44:
            old=self.metadata
            if any(a.shape!=b.shape or a.dtype!=b.dtype or not torch.equal(a,b) for a,b in (
                    (result.slots,old.slots),(result.starts,old.starts),(result.initial,old.initial),
                    (result.track_slots,old.track_slots))):
                raise RuntimeError("MD44 PLE metadata mismatch")
            self.metadata=result
            print("MD44_PLE",count44,flush=True)

    def fetch(self, input_ids: torch.Tensor, positions: torch.Tensor) -> None:
        if self.metadata is not None:
            self.metadata.tokens = input_ids

    def resolve(self, states) -> dict[str, Any]:
        shape = {"hidden": self.text.hidden, "streams": self.text.hc_streams}
        calls = {phase: {name: shape for name in (
            "qwen4exp.ple_hash@1", "qwen4exp.ple_lookup@1", "qwen4exp.ple_project@1", "qwen4exp.ple_conv@1",
            "qwen4exp.ple_conv_verify@1", "qwen4exp.ple_commit@1", "qwen4exp.context_after@1",
        )} for phase in ("prefill", "decode")}
        return self.kernels.resolve(calls)

    def forward(self, layer: int, hidden: torch.Tensor, weights: Mapping[str, torch.Tensor],
                input_ids: torch.Tensor | None = None, ticket58=None) -> torch.Tensor:
        m = self.metadata
        if m is None:
            raise RuntimeError("PLE layer ran before prepare")
        if input_ids is not None:
            m.tokens = input_ids
        if m.tokens is None:
            raise RuntimeError("PLE layer ran before prepare/fetch")
        text = self.text
        binding33 = self.store.bind(layer)
        cache = binding33.buffers()
        context, conv = cache["context"], cache["conv"]
        m.conv_pool, m.context_pool = conv, context
        values58=None
        if ticket58 is not None:
            base,values58=self._consume58(ticket58,binding33,context,conv,m,m.tokens,weights)
        else:
            base = context.index_select(0, m.slots).clone()
            if int(m.initial.numel()) != int(base.shape[0]):
                raise RuntimeError("the PLE initial-state flags do not match the request rows")
            base = self.context_base(base, m.initial, text.eos)
        m.base_context = base
        shard_names = sorted(
            (name for name in weights if name.startswith("ple.ple_embedding.ngram_embedding.shard_")),
            key=lambda name: int(name.rsplit("_", 1)[1].split(".")[0]),
        )
        phase = "decode" if m.decode or m.verify else "prefill"
        fast66=(ticket58 is not None and hidden.device.type=="npu" and hidden.dtype==torch.bfloat16
                and hidden.shape==(4,10240) and self.text.hidden==2560)
        native94=self._lookup94(m,base,weights,values58) if fast66 else None
        if fast66 and native94 is None and not getattr(self,"_fallback94",False):
            self._fallback94=True
            print("PL94_FALLBACK","PH66",flush=True)
        if native94 is None and values58 is not None:
            values58=values58.tolist()
        ids = self._host_hash32(m,base,weights,values58,fast66) if native94 is None else None
        if ticket58 is not None and ids is None and native94 is None:
            raise RuntimeError("PP60 unsupported hash after staging")
        host32 = ids is not None or native94 is not None
        if not host32:
            ids = self.kernels(phase, "qwen4exp.ple_hash@1")(
                m.tokens, m.starts, base, weights["ple.ple_embedding.layer_multipliers"],
                weights["ple.ple_embedding.ngram_heads_vocab_sizes"], weights["ple.ple_embedding.ngram_heads_offsets"],
                text.eos, text.heads_per_ngram, text.ngram,
            )
        if self.host_table is not None:
            # The table is host memory (the reference's engram cpu_offload): gather this step's
            # rows on the host, move only those (tokens x heads*width) to the device.
            if fast66 and host32:
                embeddings,packed66=self._gather66(ids) if native94 is None else (native94,True)
                if packed66 and layer in getattr(self,"_sites33",{}):
                    m.upload66=embeddings
                else:
                    embeddings=embeddings.to(device=hidden.device,dtype=hidden.dtype)
            else:
                embeddings = self.host_table.gather(ids.detach().to("cpu"))
                embeddings = embeddings.to(device=hidden.device, dtype=hidden.dtype)
        else:
            if not shard_names:
                raise RuntimeError("the PLE layer has neither a host table nor device shards")
            embeddings = self.kernels(phase, "qwen4exp.ple_lookup@1")(ids, [weights[name] for name in shard_names])
        if host32:
            result33 = self._ple33(layer,m,hidden,embeddings,weights,getattr(binding33,"generation",None))
            if result33 is not None:
                return result33
            if embeddings.device!=hidden.device:
                embeddings=embeddings.to(device=hidden.device,dtype=hidden.dtype)
        normalized, gated = self.kernels(phase, "qwen4exp.ple_project@1")(
            hidden, embeddings,
            [weights["ple." + name] for name in ("key_proj.weight", "value_proj.weight", "norm_key.weight",
                                                   "norm_query.weight", "norm_conv.weight")],
            streams=text.hc_streams, hidden_size=text.hidden, eps=text.eps,
        )
        conv_w = weights["ple.conv1d.weight"].squeeze(1)
        if m.verify:
            conv_out = self.kernels("decode", "qwen4exp.ple_conv_verify@1")(
                normalized, conv, m.slots, conv_w, dilation=text.ngram, steps=m.verify,
            )
        else:
            base_history = (text.ple_conv - 1) * text.ngram
            conv_out = self.kernels(phase, "qwen4exp.ple_conv@1")(
                normalized, conv[..., :base_history], m.slots, m.starts, m.initial, conv_w,
                dilation=text.ngram, decode=m.decode,
            )
            updated = self.kernels(phase, "qwen4exp.context_after@1")(base, m.tokens, m.lengths, text.eos)
            context[m.slots] = updated
        return gated + conv_out

    def _native54(self,work,conv,context,plan,slots,steps,base,tokens,eos):
        # The PLE33 workspace is a distinct, read-only source. Replaying
        # against the same candidate never advances history a second time.
        order=plan.index_select(0,steps.long()).reshape(-1)
        updated=work.index_select(2,order)
        conv.index_copy_(0,slots,updated)
        joined=torch.cat((base,tokens.reshape(1,4)),dim=1)
        columns=torch.arange(2,device=base.device)
        offsets=steps.long().clamp_min(0).view(-1,1)+1+columns
        tail=joined.gather(1,offsets)
        reset=torch.where(tail==eos,columns,-1).amax(dim=1,keepdim=True)
        context[slots]=torch.where(columns<reset,eos,tail)

    def _commit54(self,m,steps):
        if m.lease54 is None:
            return False
        source,serial=m.lease54
        if source[-1]!=serial:
            raise RuntimeError("PC54 stale PLE33 replay")
        conv,context,work=m.conv_pool,m.context_pool,source[5]
        device=conv.device
        if (device.type!="npu" or steps.shape!=(1,) or steps.dtype not in (torch.int32,torch.long)
                or m.slots.shape!=(1,) or m.lengths!=[4] or conv.ndim!=3
                or conv.shape[1:]!=(10240,13) or work.shape!=(1,10240,13)
                or work.dtype!=conv.dtype or conv.dtype not in (torch.bfloat16,torch.float32)
                or context.shape!=(conv.shape[0],2) or m.base_context.shape!=(1,2)
                or m.tokens.numel()!=4 or torch.npu.is_current_stream_capturing()
                or any(t.dtype!=torch.long for t in (m.slots,context,m.base_context,m.tokens))
                or not all(t.device==device and t.is_contiguous()
                           for t in (conv,context,work,m.slots,steps,m.base_context,m.tokens))):
            return False
        if conv.data_ptr()==work.data_ptr():
            raise RuntimeError("PC54 aliased window")
        eos=int(self.text.eos)
        count=getattr(self,"_ple40_count",0)+1
        audit=count in (1,2,3,40,41,42) or count%128==0
        if audit:
            if not 0<=int(steps.item())<4 or not 0<=int(m.slots.item())<conv.shape[0]:
                raise RuntimeError("PLE40 invalid index")
            window=conv.index_select(0,m.slots)
            if not torch.equal(window,work):
                raise RuntimeError("PC54 stale candidate")
        def stamp(t):
            return (t.data_ptr(),tuple(t.shape),tuple(t.stride()),t.dtype,t.device)
        signature=(stamp(conv),stamp(context),stamp(work),self.kernels.catalog.version,eos,steps.dtype)
        site=getattr(self,"_site54",None)
        if site is not None and (site[0]!=signature or site[1] is not source):
            raise RuntimeError("PC54 changed pool, catalog or PLE33 graph")
        inputs=(m.slots,steps,m.base_context,m.tokens.reshape(4))
        if site is None:
            plan=torch.tensor([list(range(i+1,i+10))+[9,10,11,12] for i in range(4)],
                              dtype=torch.long,device=device)
            buffers=tuple(t.clone() for t in inputs)
            graph=torch.npu.NPUGraph()
            stream=torch.npu.Stream()
            current=torch.npu.current_stream()
            stream.wait_stream(current)
            try:
                with torch.npu.stream(stream):
                    # Warmup is isolated from live request state.
                    self._native54(work,torch.empty_like(work),torch.empty_like(m.base_context),plan,
                                   torch.zeros_like(m.slots),*buffers[1:],eos)
                with torch.npu.graph(graph,stream=stream):
                    self._native54(work,conv,context,plan,*buffers,eos)
            finally:
                current.wait_stream(stream)
            site=(signature,source,graph,stream,buffers,plan,conv,context,work)
            self._site54=site
            print("PC54_CAPTURED",flush=True)
        else:
            for dst,src in zip(site[4],inputs,strict=True):
                dst.copy_(src)
        site[2].replay()
        m.lease54=None
        if audit:
            ref=window.clone()
            ix=steps.long().view(1,1,1)+1+torch.arange(9,device=device).view(1,1,-1)
            ref[:,:,:9]=window.gather(2,ix.expand(-1,conv.shape[1],-1))
            if not torch.equal(conv.index_select(0,m.slots),ref):
                raise RuntimeError("PLE40 suffix or history changed")
            if not torch.equal(work,window):
                raise RuntimeError("PC54 changed candidate")
            words=m.base_context.flatten().tolist()+m.tokens.flatten().tolist()
            start=int(steps.item())+1
            expected=words[start:start+2]
            if expected[-1]==eos:
                expected[0]=eos
            if context.index_select(0,m.slots).flatten().tolist()!=expected:
                raise RuntimeError("PC54 EOS history mismatch")
            print("PLE40_MATCH",count,flush=True)
            print("PC54_MATCH",count,flush=True)
        self._ple40_count=count
        if not getattr(self,"_direct_commit_seen",False):
            print("PLE_DIRECT_COMMIT",9,flush=True)
            self._direct_commit_seen=True
        return True


    def commit(self, steps: torch.Tensor, track_steps: torch.Tensor) -> None:
        m = self.metadata
        if m is None or not m.verify:
            return
        if m.tokens is None or m.base_context is None:
            raise RuntimeError("PLE verify commit is missing its inputs")
        if m.conv_pool is None or m.context_pool is None:
            raise RuntimeError("PLE verify commit is missing its state pools")
        conv = m.conv_pool
        context = m.context_pool
        # The verifier always accepts 1..D tokens. For a row with no
        # tracking destination the accepted suffix is the only state to commit.
        direct = m.untracked and m.verify == 4 and len(m.lengths) == 1
        if direct:
            history = conv.shape[-1] - m.verify
            if history < 1:
                raise ValueError("invalid PLE convolution window")
            if self._commit54(m,steps):
                return
            window = conv.index_select(0, m.slots)
            if (conv.device.type=="npu" and steps.shape==(1,) and m.slots.shape==(1,)
                    and history==9 and conv.is_contiguous()):
                # Retain the four trailing candidate columns exactly, including rejected ones.
                count=getattr(self,"_ple40_count",0)+1
                check=count in (1,2,3,40,41,42) or count%128==0
                if check and (not 0<=int(steps.item())<4 or not 0<=int(m.slots.item())<conv.shape[0]):
                    raise RuntimeError("PLE40 invalid index")
                plan=getattr(self,"_ple40_plan",None)
                if plan is None or plan.device!=conv.device:
                    plan=torch.tensor([list(range(i+1,i+10))+[9,10,11,12] for i in range(4)],
                                      dtype=torch.long,device=conv.device)
                    self._ple40_plan=plan
                order=plan.index_select(0,steps.long()).reshape(-1)
                updated=window.index_select(2,order)
                conv.index_copy_(0,m.slots,updated)
                if check:
                    ref=window.clone()
                    start=steps.long().view(-1,1,1)+1
                    ix=start+torch.arange(history,device=conv.device).view(1,1,-1)
                    ref[:,:,:history]=window.gather(2,ix.expand(-1,conv.shape[1],-1))
                    if not torch.equal(conv.index_select(0,m.slots),ref):
                        raise RuntimeError("PLE40 suffix or history changed")
                    print("PLE40_MATCH",count,flush=True)
                self._ple40_count=count
            else:
                start = steps.long().view(-1, 1, 1) + 1
                offsets = start + torch.arange(history, device=conv.device).view(1, 1, -1)
                selected = window.gather(2, offsets.expand(-1, conv.shape[1], -1))
                conv[m.slots, :, :history] = selected
            if not getattr(self, "_direct_commit_seen", False):
                print("PLE_DIRECT_COMMIT", history, flush=True)
                self._direct_commit_seen = True
        else:
            self.kernels("decode", "qwen4exp.ple_commit@1")(
                conv, m.slots, steps, m.track_slots, track_steps, verify_width=m.verify,
            )
        # Every row owns a full verify window, even when only its first token survived.
        base = m.base_context
        rows = m.tokens.reshape(base.shape[0], m.verify)
        joined = torch.cat((base, rows), dim=1)
        columns = torch.arange(base.shape[1], device=base.device)

        def suffix(indices: torch.Tensor) -> torch.Tensor:
            offsets = indices.long().clamp_min(0).view(-1, 1) + 1 + columns
            tail = joined.gather(1, offsets)
            reset = torch.where(tail == self.text.eos, columns, -1).amax(dim=1, keepdim=True)
            return torch.where(columns < reset, self.text.eos, tail)

        context[m.slots] = suffix(steps)
        if direct:
            return
        valid = (m.track_slots > 0) & (track_steps >= 0)
        if valid.any():
            context[m.track_slots[valid]] = suffix(track_steps)[valid]

    def release_graphs(self) -> None:
        self._site54 = None
        self._banks66 = None
        self._banks94 = None
        self._sites33 = {}
        self.metadata = None

    @staticmethod
    def _stamp58(binding,context,conv,m,tokens,weights):
        tables=tuple(weights["ple.ple_embedding."+name] for name in (
            "layer_multipliers","ngram_heads_vocab_sizes","ngram_heads_offsets"))
        tensors=(context,conv,m.slots,m.initial,m.starts,tokens,*tables)
        key=(getattr(binding,"generation",None),
             tuple((x.data_ptr(),x.shape,x.stride(),x.dtype,x.device) for x in tensors))
        return key,tensors

    def _start58(self,tokens,weights):
        m=self.metadata
        if (m is None or self.host_table is None or tokens.device.type!="npu" or
                m.verify!=4 or m.lengths!=[4] or m.slots.shape!=(1,) or m.starts.shape!=(2,) or
                tokens.numel()!=4 or m.initial.numel()!=1 or self.text.ngram!=3 or
                self.text.heads_per_ngram!=8 or torch.npu.is_current_stream_capturing()):
            return None
        binding=self.store.bind(1)
        pools=binding.buffers()
        ctx,conv=pools["context"],pools["conv"]
        key,refs=self._stamp58(binding,ctx,conv,m,tokens,weights)
        mult,sizes,offsets=refs[-3:]
        if (ctx.ndim!=2 or ctx.shape[1]!=2 or mult.shape!=(3,) or
                sizes.shape!=(16,) or offsets.shape!=(16,) or
                not all(x.device==tokens.device and x.dtype in (torch.int32,torch.int64)
                        for x in (ctx,m.starts,tokens,mult,sizes,offsets))):
            return None
        base=self.context_base(ctx.index_select(0,m.slots),m.initial,self.text.eos)
        packed=torch.cat([x.detach().reshape(-1).long()
                          for x in (m.starts,base,tokens,mult,sizes,offsets)])
        # One owner per call. No stale pinned buffer can survive into another request.
        host=torch.empty(43,device="cpu",dtype=torch.long,pin_memory=True)
        event=torch.npu.Event()
        current=torch.npu.current_stream()
        try:
            host.copy_(packed,non_blocking=True)
            event.record()
        except BaseException:
            current.synchronize()
            raise
        return event,host,packed,base,key,refs,m,weights,self.host_table,self.text.eos,current

    def _consume58(self,ticket,binding,ctx,conv,m,tokens,weights):
        event,host,packed,base,key,refs,owner,old,table,eos,current=ticket
        stamp,_=self._stamp58(binding,ctx,conv,m,tokens,weights)
        if (stamp!=key or owner is not m or old is not weights or self.host_table is not table
                or eos!=self.text.eos or torch.npu.current_stream()!=current):
            raise RuntimeError("PP60 stale PLE inputs or stream")
        count=getattr(self,"_calls32",0)+1
        if count<=4 or count in (40,41,42) or count%128==0:
            ref=self.context_base(ctx.index_select(0,m.slots).clone(),m.initial,eos)
            check=torch.cat([x.detach().reshape(-1).long()
                             for x in (m.starts,ref,tokens,*refs[-3:])])
            if not torch.equal(check.to("cpu"),host) or not torch.equal(base,ref):
                raise RuntimeError("PP60 stale or mismatched payload")
        return base,host

    def _lookup94(self, m, base, weights, payload):
        import ctypes
        table=self.host_table
        if (not hasattr(table,"shards") or not hasattr(table,"specs") or not hasattr(table,"order")
                or len(table.shards)!=128 or len(table.order)!=128 or table.width!=160 or table.rows<1
                or table.shards.keys()!=table.specs.keys() or m.verify!=4 or m.lengths!=[4]
                or m.slots.shape!=(1,) or m.starts.shape!=(2,) or m.tokens.numel()!=4
                or base.shape!=(1,2) or self.text.ngram!=3 or self.text.heads_per_ngram!=8):
            return None
        if (payload.shape!=(43,) or payload.device.type!="cpu" or payload.dtype!=torch.long
                or not payload.is_contiguous()):
            raise RuntimeError("PL94 invalid host payload")
        if not hasattr(self,"_kernel94"):
            try:
                self._kernel94=_compile94()
            except (OSError,RuntimeError,AttributeError) as e:
                self._kernel94=None
                self._fallback94=True
                print("PL94_FALLBACK",type(e).__name__,str(e)[:180],flush=True)
        if self._kernel94 is None:
            return None
        rows=table.rows
        order=tuple(table.order)
        shards=tuple(map(table.shards.__getitem__,order))
        # Strong references keep the storage alive. Verify tensor identity and
        # data address on every call, including replacements and set_ rebinding.
        cache=getattr(self,"_banks94",None)
        if (cache is None or cache[0] is not table or cache[1]!=rows or cache[2]!=order
                or cache[3]!=tuple(map(id,shards)) or cache[4]!=tuple(map(torch.Tensor.data_ptr,shards))):
            self._banks94=None
            if len(set(order))!=128 or any(s.shape!=(rows,160) or s.dtype!=torch.bfloat16
                    or s.device.type!="cpu" or not s.is_contiguous() for s in shards):
                return None
            # Hold detached exports while using the addresses, even if another
            # tensor later rebinds to unrelated storage.
            owners=tuple(s.detach().view(torch.int16).numpy() for s in shards)
            addresses=tuple(v.ctypes.data for v in owners)
            banks=(ctypes.c_void_p*128)(*addresses)
            trace=(ctypes.c_int64*64)()
            self._banks94=cache=(table,rows,order,tuple(map(id,shards)),addresses,shards,owners,banks,trace)
        banks,trace=cache[-2:]
        output=torch.empty((4,2560),device="cpu",dtype=torch.bfloat16,pin_memory=True)
        status=self._kernel94(payload.data_ptr(),int(self.text.eos),banks,rows,output.data_ptr(),trace)
        if status:
            raise RuntimeError(f"PL94 invalid input or embedding index {status}")
        count=getattr(self,"_calls32",0)+1
        audit=count<=4 or count in (40,41,42) or count%128==0
        if audit or getattr(table,"_small_checks",0)<12:
            ids=self._host_hash32(m,base,weights,payload.tolist(),True)
            if ids is None or trace[:]!=[v for group in ids for v in group]:
                raise RuntimeError("PL94 ID mismatch")
            expected,fast=self._gather66(ids)
            if not fast or not torch.equal(output.view(torch.int16),expected.view(torch.int16)):
                raise RuntimeError("PL94 host rows mismatch")
            if audit:print("PL94_MATCH",count,flush=True)
        else:
            self._calls32=count
        return output



    def _gather66(self,ids):
        # Hashing already yielded Python ints. Never materialize an int64
        # tensor on the normal path just to immediately convert it back.
        table=self.host_table
        def reference():
            return table.gather(torch.tensor(ids,dtype=torch.long,device="cpu"))
        if (not hasattr(table,"shards") or not hasattr(table,"order")
                or not hasattr(table,"specs") or len(table.order)!=128
                or len(table.shards)!=128 or table.width!=160 or table.rows<=0):
            return reference(),False
        order=table.order
        shards=table.shards
        rows=table.rows
        old=getattr(self,"_banks66",None)
        if old is None or old[0] is not table or old[1]!=rows or old[2]!=order:
            self._banks66=None
            if set(order)!=shards.keys() or len(set(order))!=128:
                return reference(),False
            self._banks66=old=(table,rows,list(order),[None]*128)
        banks=old[3]
        # Check complete key coverage in C, not by constructing 128 row
        # tensors. Only a touched shard needs a new view when put() replaces it.
        if shards.keys()!=table.specs.keys():
            return reference(),False
        output=torch.empty((4,2560),device="cpu",dtype=torch.bfloat16,pin_memory=True)
        dest=memoryview(output.view(torch.int16).numpy()).cast("B")
        at=0
        for group in ids:
            for idx in group:
                bank,slot=divmod(idx,rows)
                if bank<0 or bank>=128:
                    raise IndexError("invalid PLE embedding row")
                shard=shards[order[bank]]
                cached=banks[bank]
                if cached is None or cached[0] is not shard:
                    if (shard.shape!=(rows,160) or shard.dtype!=torch.bfloat16
                            or shard.device.type!="cpu" or not shard.is_contiguous()):
                        return reference(),False
                    source=memoryview(shard.detach().view(torch.int16).numpy()).cast("B")
                    banks[bank]=cached=(shard,source)
                start=slot*320
                dest[at:at+320]=cached[1][start:start+320]
                at+=320
        if at!=20480:
            raise RuntimeError("PH66 wrong byte count")
        count=self._calls32
        audit=count<=4 or count in (40,41,42) or count%128==0
        if audit or getattr(table,"_small_checks",0)<12:
            ref=reference()
            if not torch.equal(output.view(torch.int16),ref.view(torch.int16)):
                raise RuntimeError("PH66 host lookup mismatch")
            if audit:print("PH66_MATCH",count,flush=True)
        return output,True

    def _host_hash32(self, m, base, weights,values58=None,fast66=False):
        text = self.text
        n, h = text.ngram, text.heads_per_ngram
        if (self.host_table is None or m.verify != 4 or m.lengths != [4] or n != 3 or h != 8
                or m.slots.shape != (1,) or m.starts.shape != (2,) or m.tokens.numel() != 4
                or base.shape != (1, n-1)):
            return None
        p = "ple.ple_embedding."
        mult, sizes, offsets = (weights[p + name] for name in (
            "layer_multipliers", "ngram_heads_vocab_sizes", "ngram_heads_offsets"))
        if (mult.shape != (n,) or sizes.shape != offsets.shape or sizes.shape != (h*(n-1),)
                or not all(x.device == base.device and x.dtype in (torch.int32, torch.int64)
                           for x in (m.starts, m.tokens, base, mult, sizes, offsets))):
            return None
        # Keep one host transfer at the original table-lookup boundary. Never cache
        # per-request data or weight values. A reused slot may refer to a new row.
        if values58 is None:
            fields = (m.starts, base, m.tokens, mult, sizes, offsets)
            packed = torch.cat([x.detach().reshape(-1).long() for x in fields])
            values = packed.to("cpu").tolist()
        else:
            values=values58
        if values[:2] != [0,4]:
            raise RuntimeError("PLE32 single-row start offsets changed")
        seq, factors, mods, shifts = values[2:8], values[8:11], values[11:27], values[27:43]
        if any(v<=0 for v in mods):
            raise RuntimeError("PLE32 invalid hash modulus")
        # The previous token is usable unless itself EOS. The token two back
        # must also become EOS if a separator occurs at distance one.
        eos = int(text.eos)
        ids = []
        for i in range(2,6):
            a, b, c = seq[i], seq[i-1], seq[i-2]
            mixed = (a*factors[0]) ^ (b*factors[1])
            row = []
            for j in (0,8):
                if j:
                    mixed ^= (eos if b == eos else c)*factors[2]
                signed = ((mixed+(1<<63)) & ((1<<64)-1))-(1<<63)
                row.extend(signed % mods[k] + shifts[k] for k in range(j,j+8))
            ids.append(row)
        if not fast66:
            result = torch.tensor(ids, dtype=torch.long, device="cpu")
        self._calls32 = getattr(self, "_calls32", 0) + 1
        if self._calls32 <= 4 or self._calls32 in (40,41,42) or self._calls32 % 128 == 0:
            expected = self.kernels("decode", "qwen4exp.ple_hash@1")(
                m.tokens, m.starts, base, mult, sizes, offsets, text.eos, h, n)
            if fast66:
                result=torch.tensor(ids,dtype=torch.long,device="cpu")
            if not torch.equal(result, expected.to("cpu")):
                raise RuntimeError("PLE32 hash mismatch")
            print("PLE32_MATCH",self._calls32,flush=True)
            if values58 is not None:
                print("PP60_MATCH",self._calls32,flush=True)
        return ids if fast66 else result

    def _ple33_run(self, hidden, emb, work, zero, params, original=False):
        normalized, gated = self.kernels("decode", "qwen4exp.ple_project@1")(
            hidden, emb, params[:5], streams=self.text.hc_streams,
            hidden_size=self.text.hidden, eps=self.text.eps)
        if not original:
            conv=_window71(normalized,work,params[-1].squeeze(1),self.text.ngram)
        else:
            conv = self.kernels("decode", "qwen4exp.ple_conv_verify@1")(
                normalized, work, zero, params[-1].squeeze(1), dilation=self.text.ngram, steps=4)
        return gated + conv

    def _ple33(self, layer, m, hidden, embeddings, weights, generation):
        conv, ctx = m.conv_pool, m.context_pool
        cfg = self.text
        channels = cfg.hidden * cfg.hc_streams
        width = (cfg.ple_conv-1)*cfg.ngram + 4
        if (hidden.device.type != "npu" or hidden.dtype != torch.bfloat16
                or m.verify != 4 or m.lengths != [4] or m.slots.shape != (1,)
                or m.slots.dtype != torch.long or ctx.shape != (conv.shape[0],cfg.ngram-1)
                or hidden.shape != (4,channels) or embeddings.shape != (4,cfg.hidden)
                or conv.shape[1:] != (channels,width) or conv.ndim != 3
                or embeddings.dtype != hidden.dtype or torch.npu.is_current_stream_capturing()):
            return None
        params = tuple(weights["ple."+k+".weight"] for k in
                       ("key_proj","value_proj","norm_key","norm_query","norm_conv","conv1d"))
        direct66=(getattr(m,"upload66",None) is embeddings and embeddings.device.type=="cpu"
                  and layer in getattr(self,"_sites33",{}))
        if (not direct66 and embeddings.device!=hidden.device) or not all(
                x.device==hidden.device for x in (*params,conv,ctx,m.slots)):
            return None
        def stamp(t):
            return (t.data_ptr(),t.shape,t.stride(),t.dtype,t.device)
        signature = (generation, self.kernels.catalog.version, cfg.eps, cfg.ngram, cfg.hc_streams,
                     tuple(stamp(t) for t in (*params,conv,ctx)))
        if not hasattr(self,"_sites33"):
            self._sites33 = {}
        site = self._sites33.get(layer)
        if site is not None and site[0]!=signature:
            raise RuntimeError("PLE33 stale weights, slot pool or catalog")
        # Snapshot only the current slot. Captured code sees a private one-row
        # pool and slot zero. No current request tensor is captured by address.
        incoming = conv.index_select(0,m.slots)
        if site is None:
            buf = hidden.contiguous().clone()
            emb = embeddings.contiguous().clone()
            work = incoming.clone()
            zero = torch.zeros_like(m.slots)
            graph = torch.npu.NPUGraph()
            stream = torch.npu.Stream()
            current = torch.npu.current_stream()
            stream.wait_stream(current)
            try:
                with torch.npu.stream(stream):
                    self._ple33_run(buf,emb,work,zero,params)
                    work.copy_(incoming)
                with torch.npu.graph(graph,stream=stream):
                    out = self._ple33_run(buf,emb,work,zero,params)
            finally:
                current.wait_stream(stream)
            site = [signature,graph,stream,buf,emb,work,zero,out,params,0]
            self._sites33[layer] = site
            print("PLE33_CAPTURED",layer,flush=True)
        _,graph,_,buf,emb,work,zero,out,_,count = site
        buf.copy_(hidden)
        if direct66:
            # Copy straight to this graph's owned static buffer on the replay stream.
            emb.copy_(embeddings,non_blocking=True)
        else:
            emb.copy_(embeddings)
        work.copy_(incoming)
        graph.replay()
        count += 1
        audit = count<=4 or count in (40,41,42) or count%128==0
        if audit:
            if direct66:
                embeddings=embeddings.to(device=hidden.device,dtype=hidden.dtype)
                if not torch.equal(emb,embeddings):
                    raise RuntimeError("PH66 direct copy mismatch")
                print("PH66_DIRECT",count,flush=True)
            expected = self._ple33_run(hidden,embeddings,incoming,zero,params,original=True)
            if not torch.equal(out,expected) or not torch.equal(work,incoming):
                raise RuntimeError("PLE33 projection or candidate history mismatch")
        conv.index_copy_(0,m.slots,work)
        if audit:
            if not torch.equal(conv.index_select(0,m.slots),incoming):
                raise RuntimeError("PLE33 wrong destination history")
            print("PLE33_MATCH",layer,count,flush=True)
            print("PC71_MATCH",layer,count,flush=True)
        site[-1] = count
        m.lease54=(site,count)
        return out.clone()

import triton
import triton.language as tl

@triton.jit
def _conv71(X, W, History, Y, K: tl.constexpr):
    # A tile owns all time positions of 256 channels, including every write.
    c=tl.program_id(0)*256+tl.arange(0,256)
    base=3*(K-1)
    h=c*(base+4)
    for i in tl.static_range(4):
        acc=tl.full((256,),0.,tl.float32)
        for j in tl.static_range(K):
            if 3*j+i<3*(K-1):
                value=tl.load(History+h+3*j+i)
            else:
                value=tl.load(X+(3*j+i-3*(K-1))*10240+c)
            weight=tl.load(W+c*K+j)
            acc=acc+value.to(tl.float32)*weight.to(tl.float32)
        tl.store(Y+i*10240+c,acc.to(tl.bfloat16))
        tl.store(History+h+base+i,tl.load(X+i*10240+c))

def _window71(x,work,w,d):
    k=w.size(-1)
    if (x.shape!=(4,10240) or w.shape!=(10240,k) or d!=3 or k!=4
        or work.shape!=(1,10240,3*(k-1)+4) or not work.is_contiguous()
        or any(t.device!=x.device or t.dtype!=torch.bfloat16 for t in (x,work,w))):
        raise RuntimeError("PC71 incompatible convolution")
    x=x.contiguous()
    w=w.contiguous()
    y=torch.empty_like(x)
    _conv71[(40,)](x,w,work,y,k)
    return torch.nn.functional.silu(y)

def _compile94():
    import ctypes,subprocess,tempfile
    source=b'#include <stdint.h>\n#include <string.h>\n#ifdef _WIN32\n__declspec(dllexport)\n#endif\nint gather94(const int64_t *p, int64_t eos, const uint8_t *const *banks,\n             int64_t rows, uint8_t *out, int64_t *trace) {\n    if (!p || !banks || !out || !trace || rows<1 || rows>INT64_MAX/320 ||\n        p[0]!=0 || p[1]!=4) return 1;\n    const uint8_t *src[64];\n    for (int j=0;j<16;j++) if (p[11+j]<1) return 2;\n    for (int i=0;i<4;i++) {\n        uint64_t key=(uint64_t)p[4+i]*(uint64_t)p[8] ^ (uint64_t)p[3+i]*(uint64_t)p[9];\n        for (int j=0;j<16;j++) {\n            if(j==8) key^=(uint64_t)(p[3+i]==eos ? eos : p[2+i])*(uint64_t)p[10];\n            int64_t s;\n            memcpy(&s,&key,sizeof(s));\n            int64_t r=s%p[11+j];\n            if(r<0) r+=p[11+j];\n            if(p[27+j]>INT64_MAX-r) return 3;\n            int64_t id=r+p[27+j];\n            if(id<0 || id/rows>=128) return 3;\n            const uint8_t *bank=banks[id/rows];\n            if(!bank) return 4;\n            trace[16*i+j]=id;\n            src[16*i+j]=bank+(id%rows)*320;\n        }\n    }\n    for (int i=0;i<64;i++) memcpy(out+i*320,src[i],320);\n    return 0;\n}\r\n'
    with tempfile.TemporaryDirectory(prefix="ple94-") as d:
        lib=d+"/gather.so"
        try:
            subprocess.run(["/usr/bin/cc","-std=c11","-O3","-fPIC","-shared","-x","c",
                            "-o",lib,"-"],input=source,check=True,timeout=30)
        except subprocess.SubprocessError as e:
            raise RuntimeError("PL94 build failed") from e
        # PyDLL retains the GIL throughout this synchronous read of CPU buffers.
        func=ctypes.PyDLL(lib).gather94
        func.argtypes=[ctypes.c_void_p,ctypes.c_int64,ctypes.POINTER(ctypes.c_void_p),
                       ctypes.c_int64,ctypes.c_void_p,ctypes.POINTER(ctypes.c_int64)]
        func.restype=ctypes.c_int
        return func
