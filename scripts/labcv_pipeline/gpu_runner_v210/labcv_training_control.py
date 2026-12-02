"""Epoch validation, early stopping and explicit adapter warm-start for Lab-CV v2.10.
Copied into a run-local overlay of the pinned Qwen runner. No GPU import at module load.
"""
import hashlib
import json
import math
import random
import time
from pathlib import Path

PRIMARY = 'action/complete@0.5'
from labcv_semantic_eval import VERSION, WEIGHTS, report as semantic_report, vocabulary

def composite_score(report):
    x=report['composite_score']
    require(report['version']==VERSION and report['weights']==WEIGHTS and x is not None and math.isfinite(x) and 0<=x<=1, 'Composite endpoint undefined or wrong evaluation version')
    return float(x)


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda: f.read(4*1024*1024), b''):
            h.update(b)
    return h.hexdigest()


def load(path):
    return json.loads(Path(path).read_text())


def write(path, value):
    path = Path(path)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False)+'\n')
    tmp.replace(path)


def primary_score(report):
    m = report['by_family']['E']['metrics'][PRIMARY]
    x = m['f1']
    require(m['ref'] > 0 and x is not None and math.isfinite(x) and 0 <= x <= 1,
            'Primary validation endpoint undefined; inspect references before continuing')
    return float(x)


class Plateau:
    """Strictly better validation F1 by default; ties keep earlier checkpoint.
    min_delta affects patience only; best checkpoint always maximizes observed F1.
    """
    def __init__(self, patience=5, min_delta=0.0, history=None, metric='E/'+PRIMARY):
        require(isinstance(patience,int) and patience >= 1 and math.isfinite(min_delta) and 0 <= min_delta < 1,'Invalid stopping settings')
        self.patience, self.min_delta, self.metric = patience, min_delta, metric
        self.history = []
        self.best = None
        self.anchor = None
        self.bad = 0
        for row in history or []:
            self.update(row['epoch'], row['step'], row.get('score',row.get('f1')), row['checkpoint'])
            self.history[-1].update({k:v for k,v in row.items() if k not in self.history[-1]})

    def update(self, epoch, step, f1, checkpoint):
        require(isinstance(epoch,int) and epoch == len(self.history)+1 and isinstance(step,int) and step > (self.history[-1]['step'] if self.history else 0),'Invalid epoch/step sequence')
        require(math.isfinite(f1) and 0 <= f1 <= 1,'Invalid validation score')
        require(not self.stopped,'Cannot continue a stopped monitoring schedule')
        row = {'epoch':epoch,'step':step,'score':float(f1),'checkpoint':str(checkpoint)}
        if self.best is None or f1 > self.best['score']:
            self.best = row.copy()
        if self.anchor is None or f1 > self.anchor + self.min_delta:
            self.anchor = f1; self.bad = 0
        else:
            self.bad += 1
        self.history.append(dict(row, epochs_without_improvement=self.bad))
        return self.stopped

    @property
    def stopped(self):
        return self.bad >= self.patience

    def state(self):
        return {'metric':self.metric,'patience':self.patience,'min_delta':self.min_delta,
                'history':self.history,'best':self.best,'epochs_without_improvement':self.bad,
                'early_stopped':self.stopped}


def warm_start_lineage(path, revision, cfg, vocab):
    """M1 -> M1 weight-only initialization, never imports optimizer pickle."""
    path=Path(path)
    m=load(path/'run_manifest.json')
    require(not m['config'].get('exploratory_annotation_only'),'Exploratory adapter requires explicit later warm-start authorization and provenance policy')
    require(m['stage']=='M1' and not m['allow_unreleased_probe'] and m['revision']==revision,
            'Warm start requires a non-probe M1 checkpoint of the same immutable backbone')
    for k in ('rank','alpha','lora_dropout','attention'):
        require(m['config'][k]==cfg[k],f'Warm-start configuration mismatch: {k}')
    require(m['hashes'].get(Path(vocab).name)==sha(vocab),'Warm-start vocabulary mismatch')
    adapter=path/'adapter'; a=load(adapter/'adapter_config.json')
    for key, value in [('r',cfg['rank']),('lora_alpha',cfg['alpha']),('lora_dropout',cfg['lora_dropout']),('bias','none'),('peft_type','LORA')]:
        require(a.get(key)==value,f'Warm-start adapter config mismatch: {key}')
    return {'parent_manifest_sha256':sha(path/'run_manifest.json'),
            'parent_adapter_sha256':sha(adapter/'adapter_model.safetensors'),
            'parent_adapter_config_sha256':sha(adapter/'adapter_config.json'),
            'parent_checkpoint':path.name,'parent_examples':len(m['ids']),
            'policy':'adapter_weights_only_new_optimizer_scheduler_rng'}


def verify_loaded_adapter(model, checkpoint):
    """Fail if loaded PEFT weights differ from the saved adapter before any update."""
    import torch
    from peft import get_peft_model_state_dict
    from safetensors.torch import load_file
    expected=load_file(str(Path(checkpoint)/'adapter/adapter_model.safetensors'),device='cpu')
    actual=get_peft_model_state_dict(model)
    require(set(expected)==set(actual),'Loaded adapter tensor keys differ from checkpoint')
    for k,x in expected.items():
        y=actual[k].detach().cpu()
        require(x.shape==y.shape and torch.equal(x.to(y.dtype),y),f'Loaded adapter tensor differs: {k}')
    return {'checkpoint_adapter_sha256':sha(Path(checkpoint)/'adapter/adapter_model.safetensors'),
            'verified_tensors':len(expected),'verified_parameter_elements':sum(x.numel() for x in expected.values()),
            'before_optimizer_update':True}


def add_arguments(p):
    p.add_argument('--exploratory-annotation-only',action='store_true',help='Explicitly provisional annotation-only SFT, no release or human review claim')
    p.add_argument('--warm-start',type=Path,help='Trusted prior M1 checkpoint; reuse adapter only, new optimizer and schedule')
    p.add_argument('--validation-dataset',type=Path)
    p.add_argument('--validation-video-dir',type=Path)
    p.add_argument('--validation-image-dir',type=Path)
    p.add_argument('--validation-ids',type=Path)
    p.add_argument('--validation-max-new-tokens',type=int,default=8192)
    p.add_argument('--patience',type=int,default=5)
    p.add_argument('--validation-loss',action='store_true',help='Optional extra teacher-forced validation forwards (no effect on selection)')
    p.add_argument('--min-delta',type=float,default=0.0)


def prepare(a,cfg):
    """Before model load: bind validation policy/refs to the immutable run manifest."""
    require(not (a.resume and a.warm_start),'Exact resume and warm-start are mutually exclusive')
    require(not a.warm_start or a.stage=='M1','Warm start is M1-only')
    fields=[a.validation_dataset,a.validation_video_dir,a.validation_image_dir,a.validation_ids]
    require(all(fields) or not any(fields),'Provide all four validation arguments, or none')
    require(not any(fields) or a.stage=='M1','Epoch monitoring is M1-only')
    require(a.stage!='M1' or all(fields),'M1 requires released validation and epoch monitoring')
    lineage=warm_start_lineage(a.warm_start,a.revision,cfg,a.vocab) if a.warm_start else None
    if a.resume:
        lineage=load(a.resume/'run_manifest.json').get('warm_start')
    if not all(fields):
        return lineage,None,None
    from release_dataset import load_release
    from infer import BaselineDataset
    ids=load(a.validation_ids)
    require(isinstance(ids,list) and ids and all(isinstance(x,str) for x in ids) and len(set(ids))==len(ids),'Invalid validation ID list')
    exploratory=bool(getattr(a,'exploratory_annotation_only',False))
    receipt=None if exploratory else load_release(a.validation_dataset,'valid',ids,a.revision,a.vocab)
    if receipt is not None:
        require(set(ids)==set(receipt['released_ids']),'Monitor the complete fixed released validation set')
        require(receipt['max_tokens']==cfg['max_tokens'] and receipt['max_new_tokens']==a.validation_max_new_tokens,'Validation token budgets differ from release')
    ds=BaselineDataset(a.validation_dataset,a.vocab,a.validation_video_dir,a.validation_image_dir,mode='eval',split='valid',ids=ids,condition='M1')
    ds.release=receipt
    from data import safe_media
    for k in ids:
        r=ds.records[ds.examples[k]['record_id']]; v=r['visual']; ev=r['evidence']
        safe_media(a.validation_video_dir if v['kind']=='video' else a.validation_image_dir,v['source_file'])
        require(ev['spatial']['status'] in ('available','empty') and ev['protocol']['status']=='available',f'{k}: incomplete validation evidence')
        if v['kind']=='video':
            require(all(ev[n]['status'] in ('available','empty') for n in ('actionformer','mstcn')),f'{k}: incomplete validation temporal evidence')
    policy={'metric':VERSION,'weights':WEIGHTS,'evaluator_sha256':sha(Path(__file__).with_name('labcv_semantic_eval.py')),'validation_loss':a.validation_loss,'ids':ids,'dataset_hashes':receipt['dataset_hashes'] if receipt else {n:sha(a.validation_dataset/n) for n in ('examples.jsonl','evidence_records.jsonl','source_manifest.json')},
            'release_sha256':sha(a.validation_dataset/'release_manifest.json') if receipt else None,
            'scope':'exploratory_unreleased' if exploratory else 'released_validation',
            'max_new_tokens':a.validation_max_new_tokens,'patience':a.patience,'min_delta':a.min_delta,'generation_seed':42}
    history=None
    if a.resume:
        state=load(a.resume/'monitor_state.json')
        require(state['policy']==policy,'Resume monitoring policy mismatch')
        history=state['history']
        require(history and history[-1]['step']==int(a.resume.name.split('-')[-1]),'Resume checkpoint lacks corresponding completed validation')
    monitor=Plateau(a.patience,a.min_delta,history,metric=VERSION)
    require(not monitor.stopped,'Run already early-stopped; use warm start for a new phase if desired')
    return lineage,policy,(ds,monitor)


def generate_rows(model, proc, ds, out, max_tokens, max_new_tokens):
    """Same generation contract for frozen baseline CLI and in-training validation."""
    import torch
    from data import Collator
    from modeling import to_cuda
    from build import compact
    c=Collator(proc,max_tokens-max_new_tokens,mode='inference')
    eos=proc.tokenizer.convert_tokens_to_ids('<|im_end|>')
    with (out/'responses.jsonl').open('x') as f:
        for i,k in enumerate(ds.ids):
            t=time.perf_counter();torch.cuda.reset_peak_memory_stats();x=ds[i];batch=to_cuda(c([x]));torch.cuda.synchronize();s=time.perf_counter();n=batch['input_ids'].shape[1]
            with torch.inference_mode():
                y=model.generate(**batch,do_sample=False,num_beams=1,max_new_tokens=max_new_tokens,use_cache=True,eos_token_id=eos,pad_token_id=proc.tokenizer.pad_token_id)
            torch.cuda.synchronize();dt=time.perf_counter()-s;tail=y[0,n:].tolist();ended=bool(tail and tail[-1]==eos);raw=proc.tokenizer.decode(tail[:-1] if ended else tail,skip_special_tokens=False,clean_up_tokenization_spaces=False)
            row={'example_id':k,'raw_response':raw,'termination':'eos' if ended else 'generation_limit','generated_tokens':len(tail),'prepare_s':s-t,'generation_s':dt,'peak_allocated_bytes':torch.cuda.max_memory_allocated(),'peak_reserved_bytes':torch.cuda.max_memory_reserved(),'processor':c.last_report}
            f.write(compact(row)+'\n');f.flush();print(k,len(tail),ended,round(dt,2),flush=True);del y,batch,x
    write(out/'completed.json',{'n_examples':len(ds),'condition':ds.condition})


def teacher_forced_loss(model,proc,ds,max_tokens):
    import torch
    from data import Collator
    from modeling import to_cuda, assistant_ce
    coll=Collator(proc,max_tokens,mode='inspect');total=0.;tokens=0;rows=[]
    with torch.no_grad():
        for i,k in enumerate(ds.ids):
            e=ds.examples[k]
            if e['supervision']['status']=='review_required':continue
            x=ds[i]; batch=to_cuda(coll([x]));loss,n=assistant_ce(model,batch)
            require(torch.isfinite(loss).item(),'nonfinite validation loss')
            v=float(loss);total+=v;tokens+=n;rows.append({'example_id':k,'loss_sum':v,'supervised_tokens':n,'loss_mean':v/n})
            del x,batch,loss
    require(tokens>0,'No supervised validation tokens')
    return {'loss':total/tokens,'supervised_tokens':tokens,'n_examples':len(rows),'rows':rows,'scope':'teacher_forced_annotation_agreement'}


def validate_epoch(a,cfg,model,proc,monitor_bundle,policy,epoch,step,ckpt):
    """Evaluate the resident trained adapter at an epoch boundary, no extra GPU model.
    Restore training-mode flags and RNG even if evaluation fails. Persist checkpoint
    before evaluation; a failed evaluation is never interpreted as a plateau.
    """
    import torch
    import numpy as np
    from modeling import seed_all
    from evaluate import evaluate
    ds, monitor=monitor_bundle
    out=a.out/f'validation-{step:05d}';out.mkdir(exist_ok=False)
    write(out/'manifest.json',{'condition':'M1','split':'valid','revision':a.revision,'policy':policy,
                               'attention':cfg['attention'],'max_tokens':cfg['max_tokens'],
                               'adapter_sha256':sha(ckpt/'adapter/adapter_model.safetensors'),
                               'checkpoint':str(ckpt.resolve())})
    modes=[(m,m.training) for m in model.modules()]
    rng=(random.getstate(),np.random.get_state(),torch.get_rng_state(),torch.cuda.get_rng_state_all())
    try:
        model.eval();seed_all(policy['generation_seed'])
        generate_rows(model,proc,ds,out,cfg['max_tokens'],policy['max_new_tokens'])
        val_loss=teacher_forced_loss(model,proc,ds,cfg['max_tokens']) if policy['validation_loss'] else None
    finally:
        model.train(modes[0][1])
        for m,flag in modes: m.training=flag
        random.setstate(rng[0]);np.random.set_state(rng[1]);torch.set_rng_state(rng[2]);torch.cuda.set_rng_state_all(rng[3])
    report=evaluate(a.validation_dataset,out/'responses.jsonl',split='valid',ids=ds.ids)
    report['scope']=policy.get('scope','released_validation');write(out/'metrics.json',report)
    f1=primary_score(report)
    semantic=semantic_report(a.validation_dataset,out/'responses.jsonl',report,vocabulary(a.vocab),ds.ids)
    write(out/'semantic_metrics.json',semantic)
    if val_loss is not None:write(out/'validation_loss.json',val_loss)
    score=composite_score(semantic)
    stop=monitor.update(epoch,step,score,ckpt.resolve())
    # Existing training updates are flushed before this callback. Weight loss by supervised tokens.
    with (a.out/'updates.jsonl').open() as f:
        updates=[json.loads(line) for line in f if line.strip()]
    updates=[x for x in updates if x['epoch']==epoch]
    tokens=sum(x['supervised_tokens'] for x in updates)
    require(tokens>0,'Missing epoch training updates')
    monitor.history[-1].update(train_loss=sum(x['loss_mean']*x['supervised_tokens'] for x in updates)/tokens,
        train_supervised_tokens=tokens,valid_responses=report['valid'],validation_examples=report['n_examples'],
        primary_counts=report['by_family']['E']['metrics'][PRIMARY],strict_e_f1=f1,
        composite_dimensions=semantic['dimensions'],validation_loss=val_loss['loss'] if val_loss else None)
    state=dict(monitor.state(),policy=policy,last_checkpoint=str(ckpt.resolve()),
               last_metrics=str((out/'metrics.json').resolve()),last_semantic_metrics=str((out/'semantic_metrics.json').resolve()))
    write(ckpt/'monitor_state.json',state);write(a.out/'monitor_state.json',state)
    # The parent runner uploads only after the immutable snapshot is ready.
    import os
    if os.getenv('LABCV_EPOCH_BACKUP') == '1':
        try:
            from labcv_epoch_backup import ready_snapshot
            ready_snapshot(a.out,out,ckpt,epoch,step)
        except Exception as exc:
            write(out/'epoch_snapshot_error.json',{'error':str(exc),'epoch':epoch,'step':step})
            print(f'WARNING: epoch backup snapshot failed; final local artifacts retained: {exc}',flush=True)
    print(f'VALIDATION epoch={epoch} step={step} composite={score:.6f} strict_E_F1={f1:.6f} best={monitor.best["score"]:.6f} plateau={monitor.bad}/{monitor.patience}',flush=True)
    return stop
