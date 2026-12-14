#!/usr/bin/env python3
"""Inference-only evaluation of step 396, independent of original selection."""
import argparse, fcntl, importlib.metadata as md, os, signal, subprocess, sys, time, traceback
from pathlib import Path

BASE = Path(os.getenv('BASE', '/mnt/disks/labcv'))
ROOT = Path(os.getenv('TRAINER', str(Path.home() / 'LabCV_Correction_Training_Run')))
CONT = Path(os.getenv('CONTINUATION', str(Path.home() / 'LabCV_Correction_Continuation')))
sys.path.insert(0, str(CONT))
os.environ['TRAINER'] = str(ROOT)
from continue_training import (prepare_data, verify_source, read, require, sha, atomic, append,
                               rows, FrameCache, Telemetry, CFG, TOTAL, PRESENTATIONS)

STEP = 396
TAG = 'full-overview-step-00396'
STOP = False

def stop(*_):
    global STOP
    STOP = True

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--budget-minutes', type=float, default=180)
    a = p.parse_args()
    require(a.budget_minutes > 0, 'Budget must be positive')
    out = BASE / 'phase4/runs/p4-correction-v1'
    source = BASE / 'phase4/runs/p4-v1'
    ck = out / 'checkpoints/step-00396'
    folder = out / 'validation' / TAG
    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    deadline = time.monotonic() + a.budget_minutes * 60
    def stopped():
        return STOP or (out / 'PAUSE').exists() or time.monotonic() >= deadline
    # Acquire both original runner locks before making any run-directory changes.
    with (BASE / 'execution/.execution-gpu.lock').open('a') as g, (out / 'worker.lock').open('a') as l:
        try:
            fcntl.flock(g, fcntl.LOCK_EX | fcntl.LOCK_NB)
            fcntl.flock(l, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise SystemExit('Previous worker still active. Leave PAUSE in place; rerun after it exits.')
        extension = read(out / 'continuation-v1.json')
        original = read(out / 'manifest.json')
        require(extension['original_manifest_sha256'] == sha(out / 'manifest.json'), 'Original manifest changed')
        require(read(ck / 'manifest.json') == extension, 'Step 396 checkpoint lineage mismatch')
        for name, digest in read(ck / 'hashes.json').items():
            require(sha(ck / name) == digest, f'Checkpoint hash mismatch: {name}')
        for name, digest in extension['patch_hashes'].items():
            require(sha(CONT / name) == digest, f'Continuation source mismatch: {name}')
        for name, digest in original['reference_hashes'].items():
            require(sha(ROOT / name) == digest, f'Reference hash mismatch: {name}')
        for name, digest in original['code_hashes'].items():
            if name != 'run_training.py':
                require(sha(ROOT / name) == digest, f'Original code mismatch: {name}')
        require([x['step'] for x in rows(out / 'updates.jsonl')] == list(range(1, STEP + 1)), 'Training not complete')
        require(read(out / 'validation/screen-step-00396/metrics.json')['n'] == 52, 'Missing final screen')
        data, inventory, jobs, hashes = prepare_data()
        require(hashes == original['data_hashes'], 'Finalized data differ from original run')
        require(list(data['valid']) == original['full_valid_ids'], 'Full validation order mismatch')
        mf, _, _, receipts, old_val = verify_source(source, inventory, jobs)
        require({k: md.version(k) for k in mf['versions']} == mf['versions'], 'Pinned environment differs')
        for i, r in data['valid'].items():
            require(r['target']['target']['steps'] == old_val[i]['target']['steps'], 'Reference mismatch')
        cap = read(out / 'token_summary.json')['generation_cap']
        audit = read(out / 'token_preflight.json')['valid']
        require(set(audit) == set(data['valid']) and all(x['input_tokens'] + cap <= CFG['max_tokens'] for x in audit.values()), 'Token audit mismatch')
        selection = read(out / 'selection.json')
        provenance = dict(schema='p4-full-overview-explicit-checkpoint-v1', checkpoint_step=STEP,
                          checkpoint=str(ck / 'adapter'), checkpoint_hashes=read(ck / 'hashes.json'),
                          selection_policy='User-approved final epoch evaluation emphasizing correction performance; original ranking retained separately',
                          original_selection=selection, original_manifest_sha256=sha(out / 'manifest.json'),
                          continuation_sha256=sha(out / 'continuation-v1.json'), script_sha256=sha(Path(__file__)),
                          generation_cap=cap, revision=mf['revision'], full_valid_ids=list(data['valid']),
                          training_updates=0, visual_plan='original overview-only validation plan',
                          data_hashes=hashes)
        mp = folder / 'evaluation_manifest.json'
        if mp.exists():
            require(read(mp) == provenance, 'Evaluation provenance changed; refusing to mix predictions')
        else:
            require(not folder.exists(), 'Existing evaluation folder without provenance')
            atomic(mp, provenance)
        # Clear old pause marker only while holding both locks and after validation of inputs.
        (out / 'PAUSE').unlink(missing_ok=True)
        t = Telemetry(out, 'correction-evaluation-only', step=TOTAL, target_updates=TOTAL,
                      presentations=PRESENTATIONS, target_presentations=PRESENTATIONS, last_checkpoint=str(ck))
        t.update(phase='loading', operation='Loading frozen step 396 adapter for separate full validation')
        try:
            import torch
            from transformers import StoppingCriteria, StoppingCriteriaList
            from modeling import load_model, seed_all, to_cuda
            from native_train import encode
            from correction_eval import case, aggregate_new
            if not (folder / 'metrics.json').exists():
                # Keep the complete historical frame index, not just validation frames.
                cache = FrameCache(out / 'media_cache', inventory, jobs, receipts,
                                   extension['cache_gib'], extension['reserve_gib'])
                seed_all(CFG['seed'])
                model, proc, model_audit = load_model(mf['revision'], CFG['attention'], True, False,
                                                      str(ck / 'adapter'), CFG)
                require(model_audit['trainable_parameters'] == 0, 'Evaluation model must be frozen')
                atomic(folder / 'model_audit.json', model_audit)
                model.eval()
                eos = proc.tokenizer.convert_tokens_to_ids('<|im_end|>')
                class Watch(StoppingCriteria):
                    def __init__(self, n): self.n, self.last = n, 0
                    def __call__(self, input_ids, scores, **kw):
                        now = time.monotonic()
                        if now - self.last > 5:
                            t.update(generated_current=input_ids.shape[1] - self.n)
                            self.last = now
                        return torch.full((input_ids.shape[0],), stopped(), dtype=torch.bool, device=input_ids.device)
                cases = []
                with torch.inference_mode():
                    for j, (i, r) in enumerate(data['valid'].items(), 1):
                        dest = folder / 'cases' / f'{i}.json'
                        if dest.exists():
                            c = read(dest)
                            require(c['example_id'] == i and c['checkpoint_step'] == STEP, 'Case provenance mismatch')
                            cases.append(c)
                            continue
                        if stopped():
                            t.update(phase='paused', reason='Evaluation pause or budget reached'); return
                        t.update(phase='validation', tag=TAG, completed=j-1, total=len(data['valid']), current=i, operation='Encoding native video')
                        torch.cuda.reset_peak_memory_stats(); begin = time.monotonic()
                        b, meta = encode(proc, r['prompt'], r['plans'], cache, r['video_id'], None, CFG['max_tokens'], cap)
                        b = to_cuda(b); n = b['input_ids'].shape[1]
                        require(n == audit[i]['input_tokens'] and meta['visual_tokens'] == audit[i]['visual_tokens'], 'Encoded tokens differ from original preflight')
                        torch.cuda.synchronize(); prep = time.monotonic() - begin
                        t.update(operation='Generating', input_tokens=n, visual_tokens=meta['visual_tokens'], cache_gib=round(cache.usage()/1024**3,2), cache_hits=cache.hits, cache_misses=cache.misses, cache_evictions=cache.evictions)
                        begin = time.monotonic()
                        y = model.generate(**b, do_sample=False, num_beams=1, max_new_tokens=cap, use_cache=True,
                                           eos_token_id=eos, pad_token_id=proc.tokenizer.pad_token_id,
                                           stopping_criteria=StoppingCriteriaList([Watch(n)]))
                        torch.cuda.synchronize(); elapsed = time.monotonic() - begin
                        tail = y[0,n:].tolist(); ended = bool(tail and tail[-1] == eos)
                        term = 'eos' if ended else 'generation_limit' if len(tail) >= cap else 'interrupted'
                        raw = proc.tokenizer.decode(tail[:-1] if ended else tail, skip_special_tokens=False, clean_up_tokenization_spaces=False)
                        peak = torch.cuda.max_memory_allocated(); del y,b
                        if term == 'interrupted':
                            atomic(folder/'interrupted'/f'{i}.json', dict(raw_response=raw, generated_token_ids=tail, checkpoint_step=STEP))
                            t.update(phase='paused', reason='Generation interrupted'); return
                        c = dict(example_id=i, checkpoint_step=STEP, interval=r['plans'][0]['interval'], raw_response=raw,
                                 termination=term, generated_token_ids=tail, generated_tokens=len(tail), generation_s=elapsed,
                                 prepare_s=prep, input_tokens=n, visual_tokens=meta['visual_tokens'], peak_allocated_bytes=peak,
                                 **case(raw,term,old_val[i],r['target']))
                        atomic(dest,c); cases.append(c)
                        t.update(completed=j, last_case=dict(id=i,termination=term,schema_valid=c['schema_valid'],generation_s=elapsed))
                require(len(cases) == 136, 'Incomplete full validation')
                atomic(folder/'metrics.json', aggregate_new(cases))
            metrics = read(folder/'metrics.json')
            require(metrics['n'] == 136, 'Incomplete metrics')
            remote = extension['remote']
            verified = False
            if remote:
                rel = 'validation/' + TAG
                dest = remote.rstrip('/') + '/' + out.name + '/' + rel
                t.update(phase='backup',operation='Uploading separate epoch-3 evaluation')
                try:
                    subprocess.run(['rclone','copy',str(folder),dest,'--immutable','--transfers','4','--checkers','4'],check=True,timeout=900)
                    subprocess.run(['rclone','check',str(folder),dest,'--one-way'],check=True,timeout=900)
                    append(out/'backups.jsonl',dict(path=rel,destination=dest,status='verified',time=time.time())); verified=True
                except (OSError,subprocess.SubprocessError) as e:
                    append(out/'backups.jsonl',dict(path=rel,destination=dest,status='failed',error=str(e),time=time.time()))
            t.update(phase='completed',operation='Epoch-3 full evaluation complete (no training)',metrics=metrics, report_backup_verified=verified)
            print('Epoch-3 full validation:', folder/'metrics.json', 'Backup verified:',verified,flush=True)
        except BaseException as e:
            atomic(folder/'error.json',dict(error=repr(e),traceback=traceback.format_exc()))
            t.update(phase='error',error=repr(e));raise

if __name__ == '__main__': main()
