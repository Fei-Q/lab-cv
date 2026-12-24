#!/usr/bin/env python3
import argparse, os, collections, subprocess
from pathlib import Path
from common import *
def main():
    p=argparse.ArgumentParser(description='Download pinned official LSV files and requested weights')
    p.add_argument('--root',required=True);p.add_argument('--models',nargs='+',choices=MODELS,default=CFG["default_models"])
    p.add_argument('--tasks',nargs='+',choices=TASKS,default=TASKS)
    p.add_argument('--metadata-only',action='store_true');p.add_argument('--skip-models',action='store_true');p.add_argument('--workers',type=int,default=8)
    a=p.parse_args();root,lsv,models,hf=paths(a.root);root.mkdir(parents=True,exist_ok=True)
    os.environ['HF_HOME']=str(hf);os.environ['HF_HUB_CACHE']=str(hf/'hub')
    from huggingface_hub import snapshot_download
    ds=CFG['dataset']
    def download(patterns):
        snapshot_download(ds['repo'],repo_type='dataset',revision=ds['revision'],local_dir=lsv,allow_patterns=patterns,max_workers=a.workers)
    download(['README.md','requirements.txt','inference.py','generate_report.py','lsvbench/*.py','lsvbench/tasks/*.py','lsvbench/tasks/prompts/*.md','data/*','pmd/pmd.parquet','pmd/README.md'])
    media=set()
    for t in a.tasks:
        for r in rows(root,t):media.add(r['video_path'])
    print(f'{len(media)} unique referenced videos',flush=True)
    if not a.metadata_only:
        download(sorted(media))
        if not a.skip_models:
            names={CFG['models'][m]['base'] for m in a.models}
            names.update(CFG['models'][m]['adapter'] for m in a.models if 'adapter' in CFG['models'][m])
            if 'cambrian7' in names:names.add('siglip')
            for n in sorted(names):
                x=CFG['assets'][n]
                if x.get('local'):
                    verify_local_adapter(root,n);continue
                if n=='qwen3_4' and (models/n).is_symlink():
                    if (models/n).resolve().name!=x['revision'] or not (models/n/'config.json').is_file():raise RuntimeError('Qwen3 cache link is not the pinned snapshot')
                    continue
                if n=='siglip':
                    snap=Path(snapshot_download(x['repo'],revision=x['revision'],cache_dir=hf/'hub',allow_patterns=['*.json','*.safetensors','*.txt','*.model'],max_workers=a.workers))
                    ref=snap.parent.parent/'refs/main';ref.parent.mkdir(parents=True,exist_ok=True);ref.write_text(x['revision'])
                else:
                    snapshot_download(x['repo'],revision=x['revision'],local_dir=models/n,allow_patterns=['*.json','*.safetensors','*.txt','*.model','*.py','README.md'],max_workers=a.workers)
    from audit import audit
    result=audit(root,a.tasks,check_media=not a.metadata_only)
    write_json(root/'audit.json',result)
    print(json.dumps(result,indent=2))
    if result['errors']:raise SystemExit('Dataset audit failed')
if __name__=='__main__':main()
