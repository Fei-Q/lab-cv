"""Conservative revision of selected weak labels; original provenance is immutable."""
from copy import deepcopy
import re
from common import valid_events, need

def refine_case(x):
    """Transform weak targets only; do not claim video verification.
    Keep original target/provenance and record aligned source indices for each new row.
    """
    x=deepcopy(x)
    original=x['target']
    prov=x.get('provenance',[])
    out=[]; changes=[]; seen={}; dropped=[]
    for i,(interval,desc) in enumerate(original):
        p=prov[i] if i<len(prov) else {}
        flags=p.get('flags',[])
        if x['view']!='FPV' and 'fine_motion_visibility' in flags:
            dropped.append({'index':i,'reason':'tpv_unverified_plunger_motion'});continue
        if 'boundary_clipped' in flags and interval[1]-interval[0]<.25:
            dropped.append({'index':i,'reason':'subframe_boundary_fragment'});continue
        # Same physical transfer can be described by both hands. Match complementary roles
        # only when the intervals are exactly equal; no fuzzy merging of repeated actions.
        a=p.get('annotation',{})
        verb,hand,affected=a.get('verb'),a.get('hand'),a.get('affected')
        if 'hand_role' in flags and hand in ('left','right') and affected in ('left_hand','right_hand') and hand!=affected.split('_')[0]:
            src,dst=(affected.split('_')[0],hand) if verb=='take' else (hand,affected.split('_')[0])
            m=re.fullmatch(r'(?:Take|Pass) (.+) (?:from|to) (?:left|right) hand',desc)
            if m:desc=f'Transfer {m[1]} from {src} hand to {dst} hand'
        if re.match(r'^(Insert|Withdraw) .+pipette (?:into|from) ',desc):
            desc=re.sub(r'pipette (into|from) ',r'pipette tip \1 ',desc,count=1)
        key=(tuple(interval),desc)
        if key in seen:
            changes[seen[key]]['source_indices'].append(i)
            dropped.append({'index':i,'reason':'exact_duplicate','merged_into':seen[key]});continue
        seen[key]=len(out);out.append([interval,desc]);changes.append({'source_indices':[i]})
    x['raw_annotation_target']=original
    x['target']=out
    x['conversion_review']={'policy':'v2-conservative-tpv','rows':changes,'omissions':dropped}
    need(valid_events(out,x['duration']),'Invalid transformed weak target '+x['id'])
    return x
