"""Scorers shared by report and preflight. Strict structure, per-field status."""
import json,re
from util import FIELDS
def parse_atomic(raw,ns):
    text=raw.strip()
    m=re.fullmatch(r'```(?:json)?\s*(.*?)\s*```',text,re.S|re.I)
    if m:text=m.group(1)
    try:
        def unique(pairs):
            d={}
            for k,v in pairs:
                if k in d:raise ValueError('duplicate key')
                d[k]=v
            return d
        obj=json.loads(text,object_pairs_hook=unique)
    except (ValueError,TypeError):return 'unparsed',{},{}
    if not isinstance(obj,dict):return 'unparsed',{},{}
    valid_sets={'verb':set(ns['verb']),'manipulated_object':set(ns['coco_category']),'affected_object':set(ns['coco_category'])|{'none'},'hand_side':{'left','right'}}
    vals={};status={}
    for k in FIELDS:
        x=obj.get(k);x=x.strip().lower().replace(' ','_') if isinstance(x,str) else None
        if x=='unknown':status[k]='abstain';vals[k]=None
        elif x in valid_sets[k]:status[k]='valid';vals[k]=x
        else:status[k]='invalid';vals[k]=None
    structure='valid' if set(obj)==set(FIELDS) and 'invalid' not in status.values() else 'partial'
    return structure,vals,status
def parse_step(raw,options):
    m=re.fullmatch(r'(?:\*\*|`)?\s*(?:answer\s*:\s*)?([A-DU])\s*[.)]?\s*(?:\*\*|`)?',raw.strip(),re.I)
    if not m:return 'unparsed',None
    k=m[1].upper()
    if k=='U':return 'abstain',None
    return ('valid',options[k]) if k in options else ('unparsed',None)
