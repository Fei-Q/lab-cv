"""Apply small, exact-anchor modifications to a private run-local Qwen code copy.
The original repository is never edited. Source blob hashes are checked first.
"""
import hashlib
import shutil
from pathlib import Path


def blob(s):
    return hashlib.sha1(b'blob '+str(len(s)).encode()+b'\0'+s).hexdigest()


def replace(s, old, new):
    if s.count(old)!=1:
        raise RuntimeError('Pinned source anchor mismatch: '+old[:160])
    return s.replace(old,new,1)


def patch_train(s):
    s=replace(s,"bnb.optim.PagedAdamW8bit(","bnb.optim.AdamW8bit(")
    s=replace(s,'from build import dump, compact','from build import dump, compact\nimport labcv_training_control as control')
    s=replace(s,"counts=={'A':50,'B':75,'C':75,'D':75,'E':150,'F':75}","counts==s.get('family_counts',{'A':50,'B':75,'C':75,'D':75,'E':150,'F':75})")
    s=replace(s,"'M1 provisional 500-example allocation differs; change config/plan explicitly'","'M1 allocation differs from explicit training configuration'")
    s=replace(s,";a=p.parse_args()",";control.add_arguments(p);a=p.parse_args()")
    s=replace(s,";mf=fingerprint(a,cfg,ids);plan=schedule(ids,cfg,a.stage)",";mf=fingerprint(a,cfg,ids);plan=schedule(ids,cfg,a.stage)\n    lineage,policy,monitor_bundle=control.prepare(a,cfg)\n    mf.update(warm_start=lineage,monitor_policy=policy,control_sha256=control.sha(Path(control.__file__)),monitor_code_hashes={n:control.sha(HERE/n) for n in ('infer.py','evaluate.py','release_dataset.py','labcv_visual_cache.py')})")
    s=replace(s,"str(a.resume/'adapter') if a.resume else None,cfg)","str((a.resume or a.warm_start)/'adapter') if (a.resume or a.warm_start) else None,cfg)")
    s=replace(s,";dump(a.out/'model_audit.json',audit)","\n    if a.resume or a.warm_start:\n        audit['loaded_adapter_verification']=control.verify_loaded_adapter(model,a.resume or a.warm_start)\n    dump(a.out/'model_audit.json',audit)")
    s=replace(s,"require(0<=start<len(plan),'invalid resume step')","require(0<=start<len(plan),'invalid resume step');require(not a.resume or monitor_bundle is None or start==monitor_bundle[1].history[-1]['step'],'resume optimizer/monitor step mismatch')")
    s=replace(s,"first_changed=False\n    with", "first_changed=False;last_step=start;early_stopped=False\n    with")
    s=replace(s,"            if save and a.stage!='P0':save_checkpoint(model,proc,opt,scheduler,a.out,i,mf)","""            last_step=i
            if save and a.stage!='P0':
                ckpt=save_checkpoint(model,proc,opt,scheduler,a.out,i,mf)
                if monitor_bundle is not None:
                    early_stopped=control.validate_epoch(a,cfg,model,proc,monitor_bundle,policy,ep+1,i,ckpt)
                    if early_stopped:break""")
    s=replace(s,"'updates':len(plan),'probe_only'","'updates':last_step,'planned_updates':len(plan),'early_stopped':early_stopped,'best_checkpoint':monitor_bundle[1].best if monitor_bundle else None,'probe_only'")
    return s


def patch_infer(s):
    start=s.index('    # Budget identical for B1/B2/M1;')
    end=s.index("if __name__=='__main__':main()",start)
    return s[:start]+"    from labcv_training_control import generate_rows\n    generate_rows(m,proc,ds,a.out,a.max_tokens,a.max_new_tokens)\n"+s[end:]


# Preserve exact cached indices. A recording-origin lattice may request a time
# after the final available frame but before the end of its exposure interval.
# Only this physically bounded terminal-frame case is exempt from the
# ordinary half-frame nearest-neighbor tolerance.
def patch_boundary(s):
    return replace(s,
        "        require(abs(t-f['requested_time_s'])<=.5/float(fps)+1e-5,'sample not nearest native frame')",
        """        requested=f['requested_time_s'];period=1/float(fps)
        nearest=abs(t-requested)<=.5*period+1e-5
        terminal=(n==len(pts)-1 and t<requested<t+period+1e-5
                  and start<=requested<end and 'source_pts' in f)
        require(nearest or terminal,
                f"sample not nearest available native frame: {r['video_id']} index={n}/{len(pts)-1} requested={requested:.9f} actual={t:.9f}")""")

def patch_data(s):
    s=patch_boundary(s)
    s=replace(s,'@lru_cache(maxsize=32)\ndef digest(path):','def digest(path):\n    from labcv_visual_cache import source_sha\n    return source_sha(path)\n\ndef _legacy_digest(path):')
    s=replace(s,'def decode_visual(record,video_dir,image_dir,manifest):','def decode_visual(record,video_dir,image_dir,manifest):\n    from labcv_visual_cache import decode_cached\n    return decode_cached(record,video_dir,image_dir,manifest,_decode_visual)\n\ndef _decode_visual(record,video_dir,image_dir,manifest):')
    return s

def make_overlay(source, dest):
    source,dest=Path(source),Path(dest)
    expected={'train.py':'c1a2b66151dea224f45da587aa2061ef25f35dcc',
              'infer.py':'47dfa5ef43340b48c3f082caa85b9ea471c117e3', 'data.py':'be3d0d40434120158ee260f9350d3892d78d4d74', 'modeling.py':'f23632a921d65a7bf869234b4169bb02c9dc5003'}
    for n,h in expected.items():
        if h and blob((source/n).read_bytes())!=h:
            raise RuntimeError('Unexpected source blob: '+n)
    shutil.copytree(source,dest,ignore=shutil.ignore_patterns('__pycache__','*.pyc'))
    for n,fn in [('train.py',patch_train),('infer.py',patch_infer),('data.py',patch_data)]:
        p=dest/n; code=fn(p.read_text());compile(code,str(p),'exec');p.write_text(code)
    for n in ('labcv_training_control.py','labcv_visual_cache.py'):
        shutil.copyfile(Path(__file__).with_name(n),dest/n)
    return dest
