#!/usr/bin/env python3
"""Paired comparison of A0/B0/C0 official-label scores, cluster-aware exploratory CI."""
import argparse,json,random,collections,itertools
from pathlib import Path
from pilot_common import write_json

def micro(items,level='hand_verb'):
    tp=sum(x[level]['tp'] for x in items);fp=sum(x[level]['fp'] for x in items);fn=sum(x[level]['fn'] for x in items)
    return 2*tp/(2*tp+fp+fn) if (2*tp+fp+fn) else float('nan')
def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--reports',nargs='+',required=True)
    ap.add_argument('--output',required=True)
    ap.add_argument('--bootstrap',type=int,default=2000)
    a=ap.parse_args()
    reports=[json.load(open(p)) for p in a.reports]
    cond={p['condition']:p for p in reports}
    if len(cond)!=len(reports):raise ValueError('Duplicate conditions')
    mapped={c:{r['case_id']:r for r in p['per_case']} for c,p in cond.items()}
    ids=set.intersection(*(set(v) for v in mapped.values()))
    if not ids:raise ValueError('No common cases')
    eligible=sorted(i for i in ids if all(mapped[c][i]['strict_primary_eligible'] for c in mapped))
    valid_only=sorted(i for i in eligible if all(mapped[c][i]['output_valid'] for c in mapped))
    if len(eligible)<10:raise ValueError('Too few comparable clean reference-positive cases')
    clusters=collections.defaultdict(list)
    for cid in eligible:clusters[mapped[next(iter(mapped))][cid]['video_id']].append(cid)
    rng=random.Random(20261126)
    result={'compared_conditions':list(cond),'paired_complete_reference_positive_cases':len(eligible),
            'paired_valid_only_sensitivity_cases':len(valid_only),
            'recording_clusters':len(clusters),'pairs':{},
            'caution':'Primary comparison includes invalid/missing outputs as zero predictions. Bootstrap is exploratory, recording clusters are not independent participants; labels not adjudicated.'}
    for x,y in itertools.combinations(sorted(cond),2):
        base=micro([mapped[x][cid] for cid in eligible]);target=micro([mapped[y][cid] for cid in eligible]);deltas=[]
        keys=list(clusters)
        for _ in range(a.bootstrap):
            chosen=[cid for group in rng.choices(keys,k=len(keys)) for cid in clusters[group]]
            deltas.append(micro([mapped[y][cid] for cid in chosen])-micro([mapped[x][cid] for cid in chosen]))
        deltas=sorted(z for z in deltas if z==z)
        p10=int(.025*(len(deltas)-1));p90=int(.975*(len(deltas)-1))
        clean_valid_sensitivity=(micro([mapped[y][cid] for cid in valid_only])-micro([mapped[x][cid] for cid in valid_only])) if valid_only else None
        result['pairs'][f'{y}_minus_{x}']={'primary_delta_hand_verb_f1':target-base,
            'valid_outputs_only_delta_sensitivity':clean_valid_sensitivity,
            'recording_cluster_bootstrap_95pct':[deltas[p10],deltas[p90]],
            'ci_is_inferentially_limited':True}
    write_json(a.output,result);print(json.dumps(result,indent=2))
if __name__=='__main__':main()