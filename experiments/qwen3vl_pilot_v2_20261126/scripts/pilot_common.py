"""CPU-only immutable-data and output-contract helpers for the 2026-11-26 pilot."""
import hashlib,json,os,tempfile
from pathlib import Path

VERBS=frozenset(('take','put','insert','detach','open','close','press','release','shake','eject'))
CONDITIONS=('A0','B0','C0')
CONDITION_KEYS={'A0':['operations','other_visible_actions'],
                'B0':['observations','operations','other_visible_actions'],
                'C0':['entities','relations','operations','other_visible_actions']}

def read_jsonl(path):
    path=Path(path)
    with path.open(encoding='utf-8') as f:
        for n,line in enumerate(f,1):
            if line.strip():
                try:yield json.loads(line)
                except json.JSONDecodeError as exc:raise ValueError(f'{path}:{n}: {exc}') from exc

def file_sha256(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for chunk in iter(lambda:f.read(2**20),b''):h.update(chunk)
    return h.hexdigest()

def text_sha256(text):return hashlib.sha256(text.encode('utf8')).hexdigest()

def write_json(path,data):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.NamedTemporaryFile(mode='w',encoding='utf8',dir=path.parent,delete=False) as f:
        json.dump(data,f,indent=2,ensure_ascii=False,sort_keys=True);f.write('\n');tmp=f.name
    os.replace(tmp,path)

def build_prompt(root,condition):
    root=Path(root)
    if condition not in CONDITIONS:raise ValueError(condition)
    return (root/'prompts/common_contract.txt').read_text(encoding='utf8').strip()+'\n\n'+(root/f'prompts/{condition}_{ {"A0":"direct","B0":"description_first","C0":"graph_first"}[condition]}.txt').read_text(encoding='utf8').strip()

def validate_model_json(obj,condition,duration=3.0):
    """Mechanical validation only, not proof of visual or semantic correctness."""
    errors=[]
    if not isinstance(obj,dict):return ['response is not a JSON object']
    required=CONDITION_KEYS[condition]
    if list(obj.keys())!=required:errors.append('keys/order differ from '+str(required))
    for k in required:
        if not isinstance(obj.get(k),list):errors.append(f'{k} must be an array')
    if errors:return errors
    for i,o in enumerate(obj['operations']):
        if not isinstance(o,dict) or set(o)!={'verb','hand','manipulated','affected'}:
            errors.append(f'operations[{i}] must have exactly verb,hand,manipulated,affected');continue
        if o['verb'] not in VERBS:errors.append(f'operations[{i}] verb invalid')
        if o['hand'] not in ('left','right','unknown'):errors.append(f'operations[{i}] hand invalid')
        for k in ('manipulated','affected'):
            if o[k] is not None and (not isinstance(o[k],str) or not o[k].strip()):errors.append(f'operations[{i}].{k} invalid')
    def check_interval(item,prefix):
        a,b=item.get('start_s'),item.get('end_s')
        if (not isinstance(a,(int,float)) or isinstance(a,bool) or
            not isinstance(b,(int,float)) or isinstance(b,bool) or
            a<0 or b<a or b>duration+1e-5):errors.append(prefix+' invalid clip-relative interval')
    for i,o in enumerate(obj['other_visible_actions']):
        if not isinstance(o,dict) or set(o)!={'description','start_s','end_s'}:
            errors.append(f'other_visible_actions[{i}] fields invalid');continue
        if not isinstance(o['description'],str) or not o['description'].strip():errors.append(f'other_visible_actions[{i}] missing description')
        check_interval(o,f'other_visible_actions[{i}]')
    if condition=='B0':
        for i,o in enumerate(obj['observations']):
            if not isinstance(o,dict) or set(o)!={'start_s','end_s','description','certainty'}:
                errors.append(f'observations[{i}] fields invalid');continue
            check_interval(o,f'observations[{i}]')
            if o['certainty'] not in ('visible','uncertain'):errors.append(f'observations[{i}] invalid certainty')
            if not isinstance(o['description'],str) or not o['description'].strip():errors.append(f'observations[{i}] missing description')
    if condition=='C0':
        entity_ids=[]
        for i,e in enumerate(obj['entities']):
            if not isinstance(e,dict) or set(e)!={'id','type','description'}:
                errors.append(f'entities[{i}] fields invalid');continue
            if not all(isinstance(e[k],str) and e[k].strip() for k in ('id','type','description')):errors.append(f'entities[{i}] invalid strings')
            entity_ids.append(e['id'])
        if len(set(entity_ids))!=len(entity_ids):errors.append('duplicate entity IDs')
        for i,r in enumerate(obj['relations']):
            if not isinstance(r,dict) or set(r)!={'source','relation','target','start_s','end_s','certainty'}:
                errors.append(f'relations[{i}] fields invalid');continue
            if r['source'] not in entity_ids:errors.append(f'relations[{i}] source is not defined entity')
            if r['target'] is not None and r['target'] not in entity_ids:errors.append(f'relations[{i}] target is not defined entity')
            if not isinstance(r['relation'],str) or not r['relation'].strip():errors.append(f'relations[{i}] missing relation name')
            if r['certainty'] not in ('visible','uncertain'):errors.append(f'relations[{i}] invalid certainty')
            check_interval(r,f'relations[{i}]')
    return errors

def parse_generated(text,condition):
    """Return parsed response even with wrapper text; record strict JSON separately."""
    s=text.strip()
    strict=True;parse_error=None
    try:obj=json.loads(s)
    except (ValueError,TypeError) as exc:
        strict=False
        try:
            start=s.index('{');obj,end=json.JSONDecoder().raw_decode(s[start:]);parse_error='JSON wrapper or trailing generated text (not strict JSON)'
        except (ValueError,IndexError,json.JSONDecodeError):return {'parsed':None,'strict_json':False,'schema_errors':['could not parse complete JSON object'],'parse_error':str(exc)}
    errors=validate_model_json(obj,condition)
    return dict(parsed=obj,strict_json=strict,schema_errors=errors,parse_error=parse_error)


def no_truth_fields(record):
    bad={'events','reference','labels','verbs','focus','n_events','kind','answer','target','partial','screening_class','reference_class','annotations'}
    return sorted(set(record)&bad)