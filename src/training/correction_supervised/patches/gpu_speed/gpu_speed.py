"""Resume-only performance helpers for transformers 4.57.3 Qwen3-VL.
No modifications to installed packages, data, optimizer, or model parameters.
"""
import collections
import contextlib
import gc
import hashlib
import json
import math
import random
import time
import types
from pathlib import Path

import numpy as np
from execution_data import require, atomic, compact, sha

GIB = 1024**3


def batched_sdpa(module, hidden_states, cu_seqlens, position_embeddings, chunk, rotary, attention):
    """Same per-group attention as upstream, batch only independent equal-sized groups."""
    import torch
    lengths = (cu_seqlens[1:] - cu_seqlens[:-1]).tolist()
    require(lengths and len(set(lengths)) == 1 and sum(lengths) == len(hidden_states), 'Incompatible vision attention groups')
    n, length = len(lengths), lengths[0]
    q, k, v = module.qkv(hidden_states).reshape(len(hidden_states), 3, module.num_heads, -1).unbind(1)
    q, k = rotary(q, k, *position_embeddings)
    q, k, v = [x.reshape(n, length, module.num_heads, -1).transpose(1, 2) for x in (q, k, v)]
    parts = []
    for a in range(0, n, chunk):
        # HF SDPA interface returns [batch, sequence, heads, head_dim].
        y, _ = attention(module, q[a:a+chunk], k[a:a+chunk], v[a:a+chunk],
                         attention_mask=None, scaling=module.scaling, dropout=0.0, is_causal=False)
        parts.append(y.reshape(-1, module.num_heads * q.shape[-1]))
    return module.proj(torch.cat(parts, dim=0).contiguous())


def clip_keys(record):
    # Exact source frame sequence (including ordering and repeats), not just interval or case ID.
    return [hashlib.sha256(compact([record['video_id'], p['width'], p['height'],
                                  [f['source'] for f in p['frames']]]).encode()).hexdigest()
            for p in record['plans']]


def available_ram():
    try:
        for line in Path('/proc/meminfo').read_text().splitlines():
            if line.startswith('MemAvailable:'):
                return int(line.split()[1]) * 1024
    except OSError:
        pass
    return 0


class FeatureCache:
    """Ephemeral CPU cache for whole clips, all main + DeepStack features; no disk writes.
    Retains only clips with future uses. Evicts farthest next use first.
    """
    def __init__(self, cap_gib, records=(), reserve_gib=16):
        self.cap = int(cap_gib * GIB)
        self.reserve = int(reserve_gib * GIB)
        self.future = collections.defaultdict(collections.deque)
        for j, r in enumerate(records):
            for k in clip_keys(r):
                self.future[k].append(j)
        self.items = {}
        self.bytes = 0
        self.hits = self.misses = self.evictions = self.hit_tokens = 0
        self.keys = None
        self.profile_retain = None

    def begin(self, record, index):
        keys = clip_keys(record)
        for k in keys:
            require(self.future[k] and self.future[k][0] == index, 'Feature-cache training order mismatch')
            self.future[k].popleft()
        self.keys = keys

    def end(self):
        if self.keys is not None and self.profile_retain is None:
            for k in set(self.keys):
                if not self.future[k]:
                    self.drop(k)
        self.keys = None

    def drop(self, key):
        if key in self.items:
            size, _, _ = self.items.pop(key)
            self.bytes -= size

    def next_use(self, key):
        return self.future[key][0] if self.future[key] else math.inf

    def retain(self, key, grid, tensors):
        if key in self.items:
            return
        if self.profile_retain is not None:
            if key not in self.profile_retain:
                return
        elif not self.future[key]:
            return
        size = sum(x.numel() * x.element_size() for x in tensors)
        if size > self.cap:
            return
        while self.items and (self.bytes + size > self.cap or available_ram() < self.reserve + size):
            victim = max(self.items, key=self.next_use)
            if self.profile_retain is None and self.next_use(victim) < self.next_use(key):
                return
            self.drop(victim); self.evictions += 1
        if self.bytes + size > self.cap or available_ram() < self.reserve + size:
            return
        copies = tuple(x.detach().to('cpu', copy=True).contiguous() for x in tensors)
        self.items[key] = (size, tuple(grid), copies)
        self.bytes += size

    def stats(self):
        return dict(feature_cache_gib=round(self.bytes/GIB, 3), feature_hits=self.hits,
                    feature_misses=self.misses, feature_evictions=self.evictions,
                    feature_hit_tokens=self.hit_tokens)

    def forward(self, original, vision, pixels, grid_thw, **kwargs):
        import torch
        if self.keys is None or vision.training or kwargs or pixels.requires_grad:
            return original(pixels, grid_thw=grid_thw, **kwargs)
        grids = grid_thw.tolist()
        require(len(grids) == len(self.keys) and all(g[1:] == [36,48] for g in grids), 'Unexpected feature-cache grid')
        lengths = [math.prod(g) for g in grids]
        merged = [n // (vision.spatial_merge_size**2) for n in lengths]
        require(sum(lengths) == pixels.shape[0] and vision.spatial_merge_size == 2, 'Feature-cache pixel layout mismatch')
        missing = [i for i,k in enumerate(self.keys) if k not in self.items]
        self.misses += len(missing); self.hits += len(grids)-len(missing)
        self.hit_tokens += sum(merged[i] for i in range(len(grids)) if i not in missing)
        values = {}
        if missing:
            if len(missing) == len(grids):
                main, deep = original(pixels, grid_thw=grid_thw)
            else:
                chunks = pixels.split(lengths, dim=0)
                main, deep = original(torch.cat([chunks[i] for i in missing],dim=0), grid_thw=grid_thw[missing])
            require(len(deep) == len(vision.deepstack_visual_indexes) == 3, 'Unexpected DeepStack layout')
            parts = [x.split([merged[i] for i in missing],dim=0) for x in (main,*deep)]
            for j,i in enumerate(missing):
                values[i] = tuple(p[j] for p in parts)
                self.retain(self.keys[i], grids[i], values[i])
        # Hits may be evicted while storing misses; take snapshots before writes (see wrapper).
        for i, entry in self._current_hits.items():
            _, grid, tensors = entry
            require(tuple(grids[i]) == grid and all(x.shape[0] == merged[i] for x in tensors), 'Cached feature layout differs')
            values[i] = tuple(x.to(device=pixels.device) for x in tensors)
        require(len(values) == len(grids), 'Incomplete cached feature reconstruction')
        result = [torch.cat([values[i][j] for i in range(len(grids))],dim=0) for j in range(4)]
        return result[0], result[1:]

    def call(self, original, vision, pixels, grid_thw, **kwargs):
        if self.keys is None:
            return original(pixels, grid_thw=grid_thw, **kwargs)
        self._current_hits = {i:self.items[k] for i,k in enumerate(self.keys) if k in self.items}
        try:
            return self.forward(original, vision, pixels, grid_thw, **kwargs)
        finally:
            self._current_hits = {}


class GPUController:
    def __init__(self, model):
        from transformers.models.qwen3_vl import modeling_qwen3_vl as q
        self.model = model
        base = model.get_base_model()
        self.visual = base.visual
        self.layers = list(base.language_model.layers)
        require(len(self.layers)==36 and all(hasattr(l,'gradient_checkpointing') for l in self.layers), 'Unexpected decoder checkpoint layout')
        require(all(not p.requires_grad for p in self.visual.parameters()), 'Feature cache requires fully frozen vision encoder')
        self.original_checkpointing = [l.gradient_checkpointing for l in self.layers]
        require(all(self.original_checkpointing), 'Expected all 36 decoder layers checkpointed')
        self.attn = [b.attn for b in self.visual.blocks]
        require(all(isinstance(m,q.Qwen3VLVisionAttention) and m.config._attn_implementation=='sdpa' for m in self.attn), 'Unexpected vision attention implementation')
        self.original_attn = [m.forward for m in self.attn]
        self.original_vision = self.visual.forward
        self.chunk = 0
        self.active = False
        self.cache = None
        self.checkpoints = 36
        self.batch_calls = 0
        for module, original in zip(self.attn,self.original_attn):
            def f(m, hidden_states, cu_seqlens, rotary_pos_emb=None, position_embeddings=None, _orig=original, **kw):
                if (not self.active or not self.chunk or m.training or position_embeddings is None or kw):
                    return _orig(hidden_states, cu_seqlens, rotary_pos_emb=rotary_pos_emb, position_embeddings=position_embeddings, **kw)
                lens=cu_seqlens[1:]-cu_seqlens[:-1]
                # All prepared clips use 36x48 spatial patches. Unexpected shape => original path.
                if len(lens)==0 or hidden_states.shape[0]!=len(lens)*1728 or not bool((lens==1728).all().item()):
                    return _orig(hidden_states, cu_seqlens, rotary_pos_emb=rotary_pos_emb, position_embeddings=position_embeddings, **kw)
                self.batch_calls += 1
                return batched_sdpa(m,hidden_states,cu_seqlens,position_embeddings,self.chunk,
                                    q.apply_rotary_pos_emb_vision,q.ALL_ATTENTION_FUNCTIONS['sdpa'])
            module.forward=types.MethodType(f,module)
        def visual_f(m, hidden_states, grid_thw, **kw):
            if self.active and self.cache is not None:
                return self.cache.call(self.original_vision,m,hidden_states,grid_thw,**kw)
            return self.original_vision(hidden_states,grid_thw=grid_thw,**kw)
        self.visual.forward=types.MethodType(visual_f,self.visual)

    def configure(self, chunk, checkpoints):
        require(chunk in (0,4,8) and checkpoints in (36,30,24,18), 'Unsupported performance configuration')
        self.chunk=int(chunk); self.checkpoints=int(checkpoints)
        # Spread non-checkpointed layers evenly through the decoder; leave others untouched.
        disabled=set((j*36)//(36-checkpoints) for j in range(36-checkpoints)) if checkpoints<36 else set()
        for j,layer in enumerate(self.layers):
            layer.gradient_checkpointing = j not in disabled

    def train(self): self.active=True
    def evaluation(self): self.active=False

    def close(self):
        self.cache=None;self.active=False
        for m,original in zip(self.attn,self.original_attn):m.forward=original
        self.visual.forward=self.original_vision
        for m,v in zip(self.layers,self.original_checkpointing):m.gradient_checkpointing=v


def rng_snapshot():
    import torch
    return random.getstate(),np.random.get_state(),torch.get_rng_state(),torch.cuda.get_rng_state_all()


def restore_rng(s):
    import torch
    random.setstate(s[0]);np.random.set_state(s[1]);torch.set_rng_state(s[2]);torch.cuda.set_rng_state_all(s[3])


def gradient_comparison(a,b):
    import torch
    require(a.shape==b.shape and torch.isfinite(a).all() and torch.isfinite(b).all(),'Invalid profile gradient')
    norm_a=float(torch.linalg.vector_norm(a));norm_b=float(torch.linalg.vector_norm(b))
    require(norm_a>0 and norm_b>0,'Profile gradient is zero')
    return dict(gradient_relative_l2=float(torch.linalg.vector_norm(a-b))/norm_a,
                gradient_cosine=float(torch.dot(a,b))/(norm_a*norm_b))


def equivalent(ref, candidate):
    compare=gradient_comparison(ref['gradient'],candidate['gradient'])
    compare['loss_abs_delta']=abs(ref['loss']-candidate['loss'])
    compare['equivalent']=(compare['gradient_relative_l2']<=.05 and compare['gradient_cosine']>=.999
                           and compare['loss_abs_delta']<=.02 and ref['tokens']==candidate['tokens'])
    return compare


def summarize_profile(r):
    return {k:v for k,v in r.items() if k!='gradient'}


def measure(controller, batch, expected_tokens, params, ce, rng, profile_ops=False):
    """Real forward/backward, no optimizer update; restore RNG outside each test."""
    import torch
    for p in params:p.grad=None
    restore_rng(rng); controller.model.train();controller.visual.eval();controller.train()
    gc.collect();torch.cuda.empty_cache();torch.cuda.synchronize();torch.cuda.reset_peak_memory_stats()
    times=[];before=controller.batch_calls
    def pre(*_):
        start=torch.cuda.Event(enable_timing=True);end=torch.cuda.Event(enable_timing=True);start.record();times.append((start,end))
    def post(*_):times[-1][1].record()
    h1=controller.visual.register_forward_pre_hook(pre);h2=controller.visual.register_forward_hook(post)
    prof=None
    try:
        ctx=torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU],record_shapes=False,profile_memory=False) if profile_ops else contextlib.nullcontext()
        with ctx as prof:
            started=time.monotonic();loss,n=ce(controller.model,batch);require(n==expected_tokens and torch.isfinite(loss).item(),'Profile mask/loss mismatch');loss.backward();torch.cuda.synchronize();seconds=time.monotonic()-started
        peak=torch.cuda.max_memory_allocated();reserved=torch.cuda.max_memory_reserved();free,total=torch.cuda.mem_get_info()
        require(all(p.grad is not None for p in params),'Missing trainable gradient in profile')
        grad=torch.cat([p.grad.detach().flatten().float() for p in params]).cpu();require(torch.isfinite(grad).all().item(),'Nonfinite profile gradients')
        result=dict(seconds=seconds,vision_seconds=sum(a.elapsed_time(b)/1000 for a,b in times),loss=float(loss.detach())/n,tokens=n,
                    peak_allocated_gib=peak/GIB,peak_reserved_gib=reserved/GIB,free_gib=free/GIB,total_gib=total/GIB,
                    memory_safe=reserved<=total-3*GIB and free>=2*GIB,batch_calls=controller.batch_calls-before,gradient=grad)
        if profile_ops:
            result['attention_dispatch_ops']=[dict(name=x.key,count=x.count,cpu_total_us=x.cpu_time_total) for x in prof.key_averages() if ('scaled_dot_product' in x.key or 'flash_attention' in x.key or 'efficient_attention' in x.key or 'cudnn_attention' in x.key)]
        return result
    finally:
        h1.remove();h2.remove()
        for p in params:p.grad=None


def attempt(controller,batch,n,params,ce,rng,profile_ops=False):
    import torch
    try:
        return measure(controller,batch,n,params,ce,rng,profile_ops),None
    except (torch.OutOfMemoryError, RuntimeError, ValueError) as e:
        # Some attention/backend incompatibilities are RuntimeError; numerical guards are ValueError.
        err=f'{type(e).__name__}: {e}'
    for p in params:p.grad=None
    gc.collect();torch.cuda.empty_cache();torch.cuda.synchronize()
    return None,err


def profile_and_select(controller, data, ids, audit, start, batch_for, params, ce, t, out, stopped, feature_gib=16, reprofile=False):
    """Compare real no-update passes, choose conservative fast path, never alter RNG or checkpoint."""
    import torch
    path=out/'gpu_optimization_profile.json'
    remaining=ids[start*8:]
    report=dict(version=1,checkpoint_step=start,feature_cache_requested_gib=feature_gib,
                implementation_sha256=sha(Path(__file__)),thresholds=dict(gradient_relative_l2=.05,gradient_cosine=.999,loss_abs_delta=.02,minimum_speedup_fraction=.05,minimum_reserved_headroom_gib=3),tests=[])
    if path.exists() and not reprofile:
        old=json.loads(path.read_text())
        if (old.get('complete') and old.get('version')==1 and old.get('implementation_sha256')==report['implementation_sha256'] and old.get('feature_cache_requested_gib')==feature_gib
            and old.get('gpu')==torch.cuda.get_device_name(0) and old.get('torch')==torch.__version__):
            chosen=old['selected'];controller.configure(chosen['vision_batch'],chosen['checkpoint_layers'])
            if chosen['feature_cache_gib']>0:controller.cache=FeatureCache(chosen['feature_cache_gib'],[data[i] for i in remaining])
            return old
    report.update(gpu=torch.cuda.get_device_name(0),torch=torch.__version__)
    if not remaining:
        report.update(complete=True,selected=dict(vision_batch=0,checkpoint_layers=36,feature_cache_gib=0));atomic(path,report);return report
    rstate=rng_snapshot()
    largest=max(remaining,key=lambda i:audit[i]['total_tokens']);visual=max(remaining,key=lambda i:audit[i]['visual_tokens'])
    ordered=sorted(remaining,key=lambda i:audit[i]['total_tokens']);med=audit[ordered[len(ordered)//2]]['total_tokens'];multi=[i for i in remaining if len(data[i]['plans'])>1]
    middle=min(multi or remaining,key=lambda i:abs(audit[i]['total_tokens']-med))
    target=max(remaining,key=lambda i:audit[i]['supervised_tokens']);cases=list(dict.fromkeys([largest,visual,target,middle]));report['cases']=cases
    baseline_cfg=(0,36);selected=baseline_cfg;cache_choice=0
    def run(i, b, cfg, label, base=None, profile_ops=False):
        controller.configure(*cfg);t.update(phase='gpu_speed_profile',step=start,current=i,operation=f'{label}: vision batch {cfg[0]}, checkpoint {cfg[1]}/36')
        result,err=attempt(controller,b,audit[i]['supervised_tokens'],params,ce,rstate,profile_ops)
        entry=dict(example_id=i,label=label,vision_batch=cfg[0],checkpoint_layers=cfg[1],error=err)
        if result is not None:
            entry.update(summarize_profile(result))
            if base is not None:
                entry.update(equivalent(base,result));entry['speedup_fraction']=1-result['seconds']/base['seconds']
        report['tests'].append(entry);atomic(path,report)
        return result,entry
    try:
        if stopped():return None
        # Search only on worst total-length example; validate winning configuration on other extremes.
        t.update(phase='gpu_speed_profile',step=start,current=largest,operation='Preparing worst-case benchmark input');batch,_=batch_for(data[largest]);base,_=run(largest,batch,baseline_cfg,'baseline')
        require(base is not None,'Original configuration failed profile; inspect report before resume')
        best=base;vision_cfg=0
        if not stopped():
            trial,e=run(largest,batch,(4,36),'batched_vision',base)
            if trial is not None and e['equivalent'] and e['memory_safe'] and trial['batch_calls']>0 and e['speedup_fraction']>=.03:
                selected=(4,36);best=trial;vision_cfg=4
        for count in (30,24,18):
            if stopped():return None
            trial,e=run(largest,batch,(vision_cfg,count),'selective_checkpointing',base)
            if trial is None or not e.get('memory_safe') or not e.get('equivalent'):break
            if trial['seconds']<best['seconds']*.97:
                selected=(vision_cfg,count);best=trial
        if best['seconds']>base['seconds']*.95:selected=baseline_cfg;best=base
        del batch,base,best;gc.collect();torch.cuda.empty_cache()
        # Check both largest visual-token case and median multi-clip input under same RNG.
        for i in cases[1:]:
            if stopped():return None
            t.update(phase='gpu_speed_profile',step=start,current=i,operation='Preparing crosscheck input');batch,_=batch_for(data[i]);baseline,_=run(i,batch,baseline_cfg,'crosscheck_baseline')
            require(baseline is not None,'Original configuration failed crosscheck')
            if selected!=baseline_cfg:
                trial,e=run(i,batch,selected,'crosscheck_candidate',baseline)
                if trial is None or not e.get('equivalent') or not e.get('memory_safe') or e['speedup_fraction']<-.05:
                    selected=baseline_cfg
            del batch,baseline;gc.collect();torch.cuda.empty_cache()
        if stopped():return None
        # Separate dispatcher profile; timing from this instrumented pass is not used to choose speed.
        t.update(phase='gpu_speed_profile',step=start,current=middle,operation='Preparing attention dispatcher profile');batch,_=batch_for(data[middle]);prof,_=run(middle,batch,selected,'attention_dispatch',profile_ops=True)
        del prof;gc.collect();torch.cuda.empty_cache()
        # Cache benchmark: exact first-clip warm-up, remaining clips computed together.
        if feature_gib>0 and len(data[middle]['plans'])>1 and available_ram()>int((feature_gib+16)*GIB) and not stopped():
            ref,_=run(middle,batch,selected,'feature_uncached')
            if ref is not None:
                fc=FeatureCache(feature_gib);keys=clip_keys(data[middle]);fc.profile_retain={keys[0]};fc.keys=keys[:1];controller.cache=fc;controller.configure(*selected);controller.train();controller.visual.eval()
                try:
                    grid=batch['video_grid_thw'][:1];length=int(grid.prod().item())
                    with torch.no_grad(),torch.autocast(device_type='cuda',dtype=torch.bfloat16):
                        features=controller.visual(batch['pixel_values_videos'][:length].to(dtype=controller.visual.dtype),grid_thw=grid)
                    del features
                    require(keys[0] in fc.items,'Unable to warm feature cache')
                    fc.keys=keys
                    candidate,e=run(middle,batch,selected,'feature_partial_hit',ref)
                    e.update(fc.stats());atomic(path,report)
                    if candidate is not None and e.get('equivalent') and e.get('memory_safe') and e.get('speedup_fraction',0)>=.05 and fc.hits>0:
                        cache_choice=feature_gib
                except (RuntimeError,ValueError,AssertionError) as e:
                    report['feature_cache_error']=repr(e)
                finally:
                    controller.cache=None;del fc;gc.collect();torch.cuda.empty_cache()
        del batch;gc.collect();torch.cuda.empty_cache()
        if stopped():return None
        controller.configure(*selected)
        if cache_choice:controller.cache=FeatureCache(cache_choice,[data[i] for i in remaining])
        report.update(complete=True,selected=dict(vision_batch=selected[0],checkpoint_layers=selected[1],feature_cache_gib=cache_choice));atomic(path,report)
        return report
    finally:
        for p in params:p.grad=None
        restore_rng(rstate);gc.collect();torch.cuda.empty_cache()
