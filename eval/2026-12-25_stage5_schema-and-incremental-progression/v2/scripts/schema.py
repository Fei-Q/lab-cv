"""Native E5 contract and narrowly isolated serialization/verbosity variants."""
import sys,json,math
from util import *
sys.path.insert(0,str(HERE/'vendor/native'))
import prepare_corrections as pc
import evaluate as ev
import correction_eval as ce
SHORT=' Describe each step with the shortest factual action phrase(s) that preserve scientifically relevant operations, objects and distinctions. Avoid duplicated phrases, annotation counts, filler and restating the step name. Do not omit a meaningful operation merely to shorten the output.'
STEP_ONLY='Return exactly {"steps":[{"step":native_label,"time":[start,end],"objects":list_or_null,"desc":concise_factual_description_or_null,"flag":null_or_supported_qualification}]}.'
TUPLE_ONLY='Return exactly {"steps":[[native_label,start,end,objects_or_null,description_or_null,flag_or_null]]}. Each row has exactly six values in that order. For a null-time qualified occurrence use null for both start and end. Do not output field names inside rows.'
# Shared native semantics; remove only explicit correction instructions from step-only arms.
COMMON=pc.INSTRUCTION[pc.INSTRUCTION.index('All times use the supplied recording timeline'):].replace('For a corresponding same-label occurrence, omit a timing-only correction when both boundary errors are below 0.5 seconds and temporal IoU is at least 0.7. ','')
def compact(o):return json.dumps(o,separators=(',',':'),ensure_ascii=False,allow_nan=False)
def instruction(fmt):
    if fmt=='R0':return pc.INSTRUCTION
    if fmt=='R0_short':return pc.INSTRUCTION+SHORT
    if fmt in ('R1','R2'):
        return (STEP_ONLY if fmt=='R1' else TUPLE_ONLY)+' Compare with the fallible local procedural candidates; reconstruct the actual supported occurrences, including repeated occurrences. '+COMMON+SHORT
    raise ValueError(fmt)
def make_prompt(fmt,inp,history=None):
    base=instruction(fmt)
    if history is not None:
        base+=' Previous predicted execution is fallible context, not proof. Reconstruct all supported occurrences within the CURRENT requested interval; include visible continuations clipped to this interval, even if the same label appears in history. Do not output earlier intervals. Empty steps only if no current procedural occurrence is supported. Prior history (recording-relative): '+compact(history)
    keys=('protocol','recording_duration_s','interval','global_step_candidates','local','spatial')
    return {'system':pc.SYSTEM,'user_text':base+'\nEvidence:\n'+compact({k:inp[k] for k in keys})}
def as_step(x):
    if isinstance(x,dict):return x
    if isinstance(x,list) and len(x)==6:
        l,s,e,o,d,f=x
        return dict(step=l,time=None if s is None and e is None else [s,e],objects=o,desc=d,flag=f)
    return None
def parse(raw,fmt,interval):
    z={'syntax':False,'structure':False,'valid':False,'step_schema_valid':False,'correction_valid':None,'steps':[],'corrections':[],'raw_rows':0,'row_errors':[],'wrong_shape':0,'empty':False}
    def no_duplicates(items):
        out={}
        for k,v in items:
            if k in out:raise ValueError('duplicate key '+k)
            out[k]=v
        return out
    try:o=json.loads(raw,object_pairs_hook=no_duplicates,parse_constant=lambda s:(_ for _ in ()).throw(ValueError(s)))
    except (ValueError,TypeError):return z
    z['syntax']=True
    if not isinstance(o,dict) or not isinstance(o.get('steps'),list):return z
    full=fmt in ('R0','R0_short');expected={'steps','corrections'} if full else {'steps'}
    z['structure']=set(o)==expected
    rows=o['steps'];z['raw_rows']=len(rows);z['empty']=not rows
    for i,x in enumerate(rows):
        native_shape=isinstance(x,list) and len(x)==6 if fmt=='R2' else isinstance(x,dict) and set(x)==ev.FIELDS
        if not native_shape:z['wrong_shape']+=1
        step=as_step(x)
        if step is None or not isinstance(step,dict) or set(step)!=ev.FIELDS:z['row_errors'].append([i,'shape_or_fields']);continue
        try:ok=ev.valid_step(step,interval)
        except (TypeError,ValueError,KeyError):ok=False
        if not ok:
            label=step['step'];objects=step['objects']
            if not isinstance(label,str) or label not in ev.VOCAB['step'] or label=='background':reason='step_vocabulary'
            elif objects is not None and (not isinstance(objects,list) or any(not isinstance(v,str) or v not in ev.VOCAB['coco_category'] or v in ('none','left_hand','right_hand') for v in objects)):reason='object_vocabulary'
            else:reason='time_or_value'
            z['row_errors'].append([i,reason]);continue
        z['steps'].append(step)
    timed=[r for r in z['steps'] if r['time'] is not None]
    ordered=all(a['time'][0]<=b['time'][0] for a,b in zip(timed,timed[1:]))
    z['step_schema_valid']=len(z['steps'])==len(rows) and not z['wrong_shape'] and ordered
    if full:
        cor=o.get('corrections');good=[]
        if isinstance(cor,list):
            for r in cor:
                try:
                    if ce.valid_correction(r,interval):good.append(r)
                except (TypeError,ValueError,KeyError):pass
        z['corrections']=good;z['correction_valid']=isinstance(cor,list) and len(good)==len(cor)
    z['valid']=z['structure'] and z['step_schema_valid'] and (not full or z['correction_valid'])
    return z
def history_context(prior):
    records=[];gaps=[]
    for r in prior:
        j=r['job'];q=r['parsed']
        if not q['valid'] or r.get('termination')!='eos':gaps.append(j['window']);continue
        for x in q['steps']:
            if x['time'] is not None:records.append(x)
    tail=records[-CFG['history_events']:]
    out={'previous_steps':tail,'prior_unusable_windows':gaps,'omitted_steps':len(records)-len(tail)}
    while len(compact(out))>CFG['history_chars'] and out['previous_steps']:
        out['previous_steps']=out['previous_steps'][1:];out['omitted_steps']+=1
    return out
