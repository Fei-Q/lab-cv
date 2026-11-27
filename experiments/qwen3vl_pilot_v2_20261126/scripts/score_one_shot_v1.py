#!/usr/bin/env python3
"""Score A1/B1 one-shot predictions using the unchanged A0/B0 scoring logic.

Keep distinct condition names in saved reports for paired comparisons.
Private FineBio reference files must remain on the CPU scoring machine.
"""
import argparse,csv,json
from pathlib import Path
from pilot_common import read_jsonl,write_json
from score import evaluate

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--predictions',required=True)
    ap.add_argument('--reference',required=True)
    ap.add_argument('--output',required=True)
    ap.add_argument('--review-queue')
    args=ap.parse_args()
    original=list(read_jsonl(args.predictions))
    if not original:raise ValueError('No one-shot predictions')
    shots={r.get('condition') for r in original}
    if len(shots)!=1 or next(iter(shots)) not in ('A1','B1'):
        raise ValueError('Expect a single A1 or B1 run')
    shot=next(iter(shots));schema={'A1':'A0','B1':'B0'}[shot]
    normalized=[]
    for record in original:
        row=dict(record,condition=schema)
        if record.get('final_answer_text'):
            row['decoded_clean']=record['final_answer_text']
        normalized.append(row)
    refs=list(read_jsonl(args.reference))
    report,reviews=evaluate(normalized,refs)
    report['condition']=shot
    report['prompting']='genuine_video_one_shot'
    report['schema_condition']=schema
    report['demonstration_id']='TR_010'
    for item in report['per_case']:
        item['condition']=shot
    for item in reviews:
        item['condition']=shot
    write_json(args.output,report)
    if args.review_queue:
        with open(args.review_queue,'w',newline='',encoding='utf-8') as stream:
            fields=['case_id','condition','review_kind','record_index','content','visual_support','notes']
            writer=csv.DictWriter(stream,fieldnames=fields)
            writer.writeheader()
            writer.writerows(reviews)
    print(json.dumps({k:v for k,v in report.items() if k!='per_case'},indent=2))

if __name__=='__main__':
    main()
