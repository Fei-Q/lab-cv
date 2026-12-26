"""Compact observation schemas; strict validation and conservative alias normalization."""
import json, math, re
from util import CFG
OPS={
 'pick_up':(['target'],['hand']), 'put_down':(['target'],['location','hand']),
 'open':(['target'],['tool']), 'close':(['target'],['tool']),
 'attach':(['target','to'],['tool']), 'detach':(['target','from'],['tool']),
 'insert':(['target','into'],['tool']), 'remove':(['target','from'],['tool']),
 'aspirate':(['tool','source'],[]), 'dispense':(['tool','destination'],[]),
 'transfer':(['source','destination'],['tool']), 'mix':(['target'],['tool']),
 'move':(['target'],['destination','tool']), 'press':(['target'],['tool']),
 'activate':(['target'],[]), 'deactivate':(['target'],[]),
 'observe':(['target'],[]), 'adjust':(['target'],['tool']),
 'discard':(['target'],['destination']), 'other':([],['target','tool','source','destination','location','hand','from','to','into','note'])
}
# Only unambiguous spelling aliases; no inference of undocumented semantics.
ALIASES={'pickup':'pick_up','putdown':'put_down','dispensing':'dispense','aspirating':'aspirate','mixing':'mix','opening':'open','closing':'close'}
PREDS={'picked_up':False,'put_down':False,'opened':False,'closed':False,
 'attached_to':True,'detached_from':True,'inserted_into':True,'removed_from':True,
 'aspirates_from':True,'dispenses_into':True,'mixed':False,'mixed_with':True,
 'moved_to':True,'pressed':False,'activated':False,'deactivated':False,
 'observed':False,'adjusted':False,'discarded':False,'discarded_into':True}
PRED_ALIASES={'pickedup':'picked_up','putdown':'put_down','aspirated_from':'aspirates_from','dispensed_into':'dispenses_into'}
ID=re.compile(r'^e[1-9][0-9]{0,5}$')
STAT={'seen','uncertain'}
def jcompact(x):return json.dumps(x,separators=(',',':'),ensure_ascii=False,allow_nan=False)
def empty_state():return {'entities':{},'ledger':[],'gaps':[]}
def history_context(state):
    ledger=state['ledger'];entities=state['entities']
    recent=ledger[-CFG['history_events']:]
    ids=[] 
    for e in reversed(recent):
        for k in e['entity_ids']:
            if k not in ids:ids.append(k)
    ids+= [k for k in reversed(list(entities)) if k not in ids]
    chosen=ids[:CFG['history_entities']]
    nxt=max([int(k[1:]) for k in entities]+[0])+1
    ctx={'known':{k:entities[k] for k in chosen},'recent':[{'s':e['s'],'e':e['e'],'record':e['record'][2:]} for e in recent],
         'new_ids_start_at':nxt,'prior_windows_unparsed':state['gaps'],'omitted_events':len(ledger)-len(recent),'omitted_entities':len(entities)-len(chosen)}
    # Keep all entity references in displayed recent events valid; drop oldest recent entries as needed.
    def clean():
        ctx['recent']=[{'s':e['s'],'e':e['e'],'record':e['record'][2:]} for e in recent if set(e['entity_ids'])<=set(ctx['known'])]
        ctx['omitted_events']=len(ledger)-len(ctx['recent']);ctx['omitted_entities']=len(entities)-len(ctx['known'])
    clean()
    while len(jcompact(ctx))>CFG['history_chars'] and recent:
        recent=recent[1:];clean()
    while len(jcompact(ctx))>CFG['history_chars'] and chosen:
        chosen.pop();ctx['known']={k:entities[k] for k in chosen};clean()
    return ctx
def prompt(fmt,state=None,offset=0):
    base=("Watch only this 24-second first-person lab video. Reconstruct the actual visible procedural activity, not an expected protocol. "
          "Describe meaningful manipulation, preparation, instrument interaction and state transitions, including attempts and reversals. "
          "Distinguish handling a tool from using it: picking up and putting down a pipette does not establish liquid transfer. "
          "Do not infer hidden liquid, volume, substance, intentions, success, or identity from protocol expectations. "
          "If an event is plausible but the footage is insufficient, mark uncertain; omit pure guesses. "
          "Report local times in seconds from the start of THIS clip, 0 through 24, ordered by start. "
          "Use minimal events sufficient to reconstruct the procedure; avoid repetitive frame captions. No new procedural action: empty events. "
          "Return only the requested JSON; no markdown, commentary, summary or reasoning. ")
    if fmt=='R0':
        return base+'Return a JSON array of [start,end,description,status]. Description is compact free text; status is "seen" or "uncertain". Format-only invented example: [[1,3,"opens a tube","seen"]].'
    names=("Return JSON object with exactly keys new (object mapping e1,e2,... to short literal object descriptions) and events (array). "
           "IDs denote individual physical instances, not categories. Distinguish two visibly different tubes; use only grounded descriptors, short nouns, observable attributes. "
           "Do not invent identity across occlusion. Use null for an unresolved argument only with uncertain status; unknown is not another object. "
           "Use previously listed IDs only when continuity is supported; otherwise assign a fresh ID. New entries must be used by an event. "
           "If no events use "+'{"new":{},"events":[]}'+". ")
    if fmt=='R1':
        roles='; '.join(k+'('+','.join(req)+(';' if opt else '')+','.join(opt)+')' for k,(req,opt) in OPS.items())
        spec=("Each event is [start,end,operation,roles,status]; roles is an object mapping role names to IDs. "
              "Use operations and role names below. Roles before semicolon required, after semicolon optional. "
              "For other, include note with a short literal action phrase. Do not force a poor category; use other. "
              "Use status seen or uncertain. Do not add atomic hand actions unless meaningful. "+
              roles+'. Format-only invented example: {"new":{"e1":"tube"},"events":[[1,3,"open",{"target":"e1"},"seen"]]}.')
    elif fmt=='R2':
        spec=("Each event is [start,end,subject,predicate,object,status], a graph edge with a time interval. "
              "Subject and object are instance IDs; object must be null for unary predicates. "
              "Use one edge per meaningful transition, not continuous states. Binary predicates: "+
              ', '.join(k for k,v in PREDS.items() if v)+". Unary predicates: "+', '.join(k for k,v in PREDS.items() if not v)+
              '. For an unlisted relation use predicate "other: short literal phrase", and null or a grounded object ID. Status seen or uncertain. '
              'Format-only invented example: {"new":{"e1":"tube"},"events":[[1,3,"e1","opened",null,"seen"]]}.')
    else:raise ValueError(fmt)
    if state is None:
        return base+names+spec+' No prior history is provided; start a local registry at e1.'
    return base+names+spec+f' Current clip begins at sequence second {offset}. Prior event times s,e below are sequence-relative, not local. '
    # history suffix appended by make_prompt
def make_prompt(fmt,state=None,offset=0):
    text=prompt(fmt,state,offset)
    if state is not None:
        text+=('Do not repeat prior events unless a new portion is actually observed in this clip. Historical predictions are fallible: do not treat them as visual proof. '
               'Do not revise or copy old events into output. Report observed continuation within this window if visible; later audit can connect them. '
               'Allocate new IDs at or above new_ids_start_at; do not reuse omitted IDs. If prior identity is uncertain, use a fresh ID. '
               'Compact prior context: '+jcompact(history_context(state)))
    return text
def parse(raw,fmt,known=None,next_id=1):
    known=known or {};normalized=[];syntax=False
    def check(ok,msg):
        if not ok:raise ValueError(msg)
    def unique_pairs(pairs):
        z={}
        for k,v in pairs:
            check(k not in z,'duplicate JSON key '+k);z[k]=v
        return z
    try:
        z=json.loads(raw,object_pairs_hook=unique_pairs,parse_constant=lambda x:(_ for _ in ()).throw(ValueError('nonfinite '+x)));syntax=True
        if fmt=='R0':events=z;new={}
        else:
            check(isinstance(z,dict) and set(z)=={'new','events'},'expected exact new/events object')
            new=z['new'];events=z['events'];check(isinstance(new,dict),'new must be object')
            for k,v in new.items():
                check(ID.fullmatch(k) is not None and int(k[1:])>=next_id and k not in known,'invalid/reused entity ID '+k)
                check(isinstance(v,str) and 0<len(v.strip())<=100,'invalid entity descriptor')
        check(isinstance(events,list),'events must be list')
        last=-1;used=set();result=[];allowed=set(known)|set(new)
        for index,r in enumerate(events):
            check(isinstance(r,list) and len(r)=={'R0':4,'R1':5,'R2':6}[fmt],f'event {index}: arity')
            s,e=r[:2];check(all(type(t) in (int,float) and math.isfinite(t) for t in [s,e]) and 0<=s<=e<=CFG['window_s'] and s>=last,'bad time/order');last=s
            status=r[-1];check(isinstance(status,str) and status in STAT,'invalid status')
            ids=[]
            def entity(x,nullable=False):
                if x is None:
                    check(nullable,'unresolved role must be marked uncertain');return
                check(isinstance(x,str) and x in allowed,'undeclared/invalid entity '+str(x));ids.append(x);used.add(x)
            r=list(r)
            if fmt=='R0':check(isinstance(r[2],str) and 0<len(r[2].strip())<=500,'bad description')
            elif fmt=='R1':
                op,args=r[2:4];check(isinstance(op,str) and isinstance(args,dict),'invalid op/roles')
                canon=ALIASES.get(op,op)
                if op!=canon:normalized.append([index,op,canon]);r[2]=canon
                check(canon in OPS,'unknown operation; use other')
                req,opt=OPS[canon];check(set(req)<=set(args)<=set(req+opt),'wrong role keys for '+canon)
                if canon=='other':check(isinstance(args.get('note'),str) and 0<len(args['note'].strip())<=200,'other requires note')
                for k,v in args.items():
                    if k!='note':entity(v,status=='uncertain')
            else:
                sub,pred,obj=r[2:5];check(isinstance(pred,str),'invalid predicate');entity(sub,status=='uncertain')
                canon=PRED_ALIASES.get(pred,pred)
                if pred!=canon:normalized.append([index,pred,canon]);r[3]=canon
                if canon.startswith('other:'):
                    check(0<len(canon[6:].strip())<=200,'empty other');entity(obj,True)
                else:
                    check(canon in PREDS,'unknown predicate; use other:')
                    if PREDS[canon]:entity(obj,status=='uncertain')
                    else:check(obj is None,'unary predicate requires null object')
            result.append({'record':r,'s':s,'e':e,'entity_ids':list(dict.fromkeys(ids))})
        check(set(new)<=used,'unreferenced new entities')
        return dict(syntax=syntax,strict=not normalized,valid=True,aliases=normalized,new=new,events=result,error=None)
    except (ValueError,TypeError,KeyError,OverflowError) as exc:
        return dict(syntax=syntax,strict=False,valid=False,aliases=normalized,new={},events=[],error=str(exc))
def update_state(state,result,offset,window_id):
    # Append-only, never silently equate entities or deduplicate events.
    if not result['valid']:
        state['gaps'].append(window_id);return
    state['entities'].update(result['new'])
    for i,e in enumerate(result['events']):
        state['ledger'].append(dict(e,s=e['s']+offset,e=e['e']+offset,window_id=window_id,event_id=f'{window_id}:{i}'))
