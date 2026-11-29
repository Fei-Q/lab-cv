"""Verify receipt/payload checksums and requested identity coverage; not accuracy evaluation."""
import argparse,sys
from common import *
def main():
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);p.add_argument('--scope',choices=['smoke','full'],required=True);p.add_argument('--model',choices=['all',*MODELS],default='all');a=p.parse_args();recs,imgs=select(a.scope);summary={}
    for m in MODELS if a.model=='all' else [a.model]:
        cases=[(r['video_id'],a.out/m/r['video_id']) for r in recs] if m in ('mstcn','actionformer') else [(i['file_name'],a.out/m/i['video_id']/Path(i['file_name']).stem) for i in imgs];missing=[];bad=[];fps=set()
        for key,folder in cases:
            try:
                r=json.loads((folder/'receipt.json').read_text());assert r['key']==key and set(r['files'])==({'framewise_scores.npz','framewise_labels.txt','segments_all.json','segments_steps_only.json','run_manifest.json'} if m=='mstcn' else {'candidates_all.json','run_manifest.json'} if m=='actionformer' else {'prediction.json'}) and all((folder/f).is_file() and sha(folder/f)==h for f,h in r['files'].items());fps.add(r['run_fingerprint'])
            except FileNotFoundError:missing.append(key)
            except Exception:bad.append(key)
        summary[m]={'required':len(cases),'complete':len(cases)-len(missing)-len(bad),'missing':missing,'invalid':bad,'run_fingerprints':sorted(fps)}
    print(json.dumps(summary,indent=2));atomic_json(a.out/f'coverage_{a.scope}_{a.model}.json',summary)
    if any(v['missing'] or v['invalid'] or len(v['run_fingerprints'])!=1 for v in summary.values()):sys.exit(2)
if __name__=='__main__':main()
