#!/usr/bin/env python3
"""Read-only CPU analysis of completed metadata, even before frames finish."""
import argparse,json,collections
from pathlib import Path
from execution_data import rows,atomic,require
from sampling import describe,schedule,validation_screen,group,DEFAULT_MIX
from evaluate import baseline_cases
from prepare import validate

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--dataset',type=Path,default=Path('/mnt/disks/labcv/phase4/datasets/phase4-v1'));p.add_argument('--out',type=Path,required=True);p.add_argument('--examples-per-epoch',type=int);p.add_argument('--epochs',type=int,default=2);p.add_argument('--validation-bases',type=int);a=p.parse_args()
    require(a.out.resolve().is_relative_to(Path('/mnt/disks/labcv/phase4/audits').resolve()),'Use separate phase4/audits output')
    require((a.dataset/'build_complete.json').is_file(),'Metadata construction not complete');validate(a.dataset,media=False)
    prov={q['example_id']:q for q in rows(a.dataset/'provenance.jsonl')};data={}
    for sp in ('train','valid'):
        data[sp]=[dict(id=x['example_id'],input=x,target=y['target'],provenance=prov[x['example_id']]) for x,y in zip(rows(a.dataset/sp/'inputs.jsonl'),rows(a.dataset/sp/'targets.jsonl'))]
    n=a.examples_per_epoch or len(group(data['train']));plan=schedule(data['train'],n,a.epochs,8,42);screen=validation_screen(data['valid'],a.validation_bases or min(8,len(group(data['valid']))),42)
    summary={sp:describe(d) for sp,d in data.items()};summary.update(epoch_samples=[describe([data['train'][i] for ep,ids in plan if ep==e for i in ids]) for e in range(1,a.epochs+1)],epoch_screen=describe(screen),screen_ids=[r['id'] for r in screen],planned_updates=len(plan),previous_phase_seconds_per_presentation=10.54,old_throughput_reference_minutes=n*a.epochs*10.54/60,warning='Historical timing reference only; new visual/text token counts can increase cost.')
    summary['full_valid_B0']=baseline_cases(data['valid'],a.out/'B0');atomic(a.out/'pool_report.json',summary);print(json.dumps(summary,indent=2))
if __name__=='__main__':main()
