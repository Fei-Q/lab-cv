#!/usr/bin/env python3
"""Immutable supervision review and dataset release for v2.10.
No automatic approval. Annotation-derived acceptance is not a visual-truth judgment.
"""
import argparse, copy, json, re, shutil
from datetime import datetime, timezone
from pathlib import Path
from build import load, dump, jsonl, sha, sha_bytes, compact
from data import require, read_rows, index, safe_media
from evaluate import validate_output
from jsonschema import Draft202012Validator
from build import HERE

CORE=('examples.jsonl','evidence_records.jsonl','source_manifest.json')

def hash_record(x):return sha_bytes(json.dumps(x,sort_keys=True,ensure_ascii=False,separators=(',',':'),allow_nan=False).encode())
def hashes(root):return {n:sha(root/n) for n in CORE}
def tables(root):
    return index(read_rows(root/'examples.jsonl'),'example_id'),index(read_rows(root/'evidence_records.jsonl'),'record_id')
def packet_digest(e,r):return hash_record({'example':e,'record':r})
def review_packets(root):
    examples,records=tables(root);out=[]
    for k,e in examples.items():
        r=records[e['record_id']];out.append({'example_id':k,'input_digest':packet_digest(e,r),'family':e['family'],'split':e['split'],'video_id':r['video_id'],'visual_ref':r['visual'],'question':e['question'],'candidate_ids':[x['id'] for x in r['evidence']['actionformer'].get('records',[]) if x['id'] in e['question']] if e['family']=='D' else [],'proposed_target':e['target'],'source_refs':e['supervision']['source_refs'],'decision':None,'reviewer':None,'basis':None,'notes':None,'corrected_target':None,'media_identity_confirmed':False})
    return out

def verified_candidate(e,r,target):
    require(len(target.get('verification',[]))==1,'D requires exactly one reviewed candidate assessment')
    q=target['verification'][0];candidates=[c for c in r['evidence']['actionformer'].get('records',[]) if re.search(r'(?<![\w-])'+re.escape(c['id'])+r'(?![\w-])',e['question'])]
    require(len(candidates)==1 and candidates[0]['id']==q['candidate_ref'],'reviewed candidate must match queried candidate')
    if 'actions' in target:
        actions=target['actions']
        if q['assessment']=='revise':require(len(actions)==1 and q.get('corrected_action_ref')==actions[0].get('id'),'revise requires one linked corrected action')
        else:require(not actions and not any(k.startswith('corrected_') for k in q),'non-revise must not contain corrections')
    elif q['assessment']=='revise':raise ValueError('legacy D projection cannot encode correction; regenerate')

def apply_review(root,decisions,out):
    require(not out.exists(),'new output directory required');examples,records=tables(root);dec=index(decisions,'example_id');require(set(dec)<=set(examples),'unknown review ID');new=[];receipts=[];prior={}
    if (root/'review_manifest.json').is_file():
        rm=load(root/'review_manifest.json');require(rm['dataset_hashes']==hashes(root) and rm['review_receipts_sha256']==sha(root/'review_receipts.jsonl'),'stale prior review receipts');prior=index(read_rows(root/'review_receipts.jsonl'),'example_id')
    for k,e in examples.items():
        r=records[e['record_id']];x=copy.deepcopy(e);d=dec.get(k)
        if d is None or d.get('decision') is None:
            if k in prior:receipts.append(prior[k])
            new.append(x);continue
        require(d['input_digest']==packet_digest(e,r),'stale review packet '+k);kind=d['decision'];require(kind in ('accept_annotation','human_verified','exclude'),'invalid review decision')
        require(all(isinstance(d.get(key),str) and d[key].strip() for key in ('reviewer','basis','notes')),'reviewer, basis and notes required')
        require(not d.get('corrected_target') or kind=='human_verified','only human-verified decisions can correct target')
        if kind=='accept_annotation':
            require(e['family']!='D' and e['supervision']['status']!='review_required','requires actual visual review')
            require(not (e['family']=='E' and not e['target'].get('actions')),'empty reference window requires visual review, not assumed absence')
            require(d['basis'] in ('reviewed_batch_policy','annotation_inspection'),'annotation acceptance must identify scope')
        if kind=='human_verified':
            require(d['basis']=='sampled_visual_review','human verification must review the actual model-facing visual scope')
            if d.get('corrected_target') is not None:x['target']=d['corrected_target']
            validate_output(x['target'],x,r)
            if e['family']=='D':verified_candidate(x,r,x['target'])
            x['supervision']['status']='human_verified'
        if kind=='exclude':x['eligibility']={'sft_ready':False,'reasons':['review_excluded']}
        else:x['eligibility']={'sft_ready':False,'reasons':['processor_and_release_pending']}
        x['supervision']['derived'].append({'review_decision':kind,'review_scope':d['basis'],'reviewer':d['reviewer'],'original_target_sha256':hash_record(e['target'])})
        receipts.append({'example_id':k,'decision':kind,'reviewer':d['reviewer'],'basis':d['basis'],'notes':d['notes'],'media_identity_confirmed':d.get('media_identity_confirmed') is True,'input_digest':d['input_digest'],'target_sha256':hash_record(x['target']),'reviewed_example_sha256':hash_record(x),'record_sha256':hash_record(r)})
        new.append(x)
    out.mkdir(parents=True)
    for n in ('evidence_records.jsonl','source_manifest.json','plan.json','slot_status.jsonl','review_queue.jsonl'):
        if (root/n).is_file():shutil.copyfile(root/n,out/n)
    jsonl(out/'examples.jsonl',new);jsonl(out/'review_receipts.jsonl',receipts);dump(out/'review_manifest.json',{'status':'reviewed_not_released','parent_hashes':hashes(root),'dataset_hashes':hashes(out),'review_receipts_sha256':sha(out/'review_receipts.jsonl'),'n_decisions':len(receipts)})
    return len(receipts)

def load_release(root,split,ids,revision=None,vocab=None):
    """Readback gate used by train and infer. Hashes bind released data, not proof of annotation truth."""
    root=Path(root);p=root/'release_manifest.json';require(p.is_file(),'not released: dataset release receipt required');m=load(p)
    require(m['status']=='released' and m['split']==split and m['dataset_hashes']==hashes(root),'stale or wrong-split release receipt')
    require(set(ids)<=set(m['released_ids']),'requested examples are outside released set')
    require(m['review_receipts_sha256']==sha(root/'review_receipts.jsonl') and m['processor_report_sha256']==sha(root/'processor_audit.json'),'release audit hashes differ')
    if revision:require(m['model_revision']==revision,'processor release model revision mismatch')
    if vocab:require(m['vocab_sha256']==sha(vocab),'released vocabulary differs')
    return m

def validate_primary_plan(plan):
    canonical=load(HERE/'validation_plan_74.json');require(len(plan['slots'])==74 and plan['counts']==canonical['counts'],'validation plan size/allocation mismatch')
    old=index(canonical['slots'],'slot_id');new=index(plan['slots'],'slot_id');require(set(old)==set(new),'validation slot IDs differ')
    changed=[k for k in old if old[k]!=new[k]]
    if changed:
        require(all(old[k]['family']==new[k]['family']=='A' and old[k]['protocol_id']==new[k]['protocol_id'] for k in changed),'non-A or protocol-changing substitution')
        approval=plan.get('approval',{});require(plan.get('status')=='approved_image_slot_repair' and approval.get('slots_sha256')==hash_record(plan['slots']) and approval.get('original_plan_sha256')==sha(HERE/'validation_plan_74.json') and all(isinstance(approval.get(k),str) and approval[k].strip() for k in ('approved_by','note')),'proposed validation substitutions require explicit approval before release')
        require({x['slot_id'] for x in plan['substitutions']}==set(changed),'substitution record mismatch')

def release(root,report_path,ids,out,revision,vocab,max_tokens=32768,max_new_tokens=8192):
    require(not out.exists(),'new output directory required');examples,records=tables(root);require(ids and len(ids)==len(set(ids)) and set(ids)<=set(examples),'invalid release IDs')
    split_set={examples[k]['split'] for k in ids};require(len(split_set)==1 and split_set<= {'train','valid'},'mixed/test split release');split=next(iter(split_set))
    review_manifest=load(root/'review_manifest.json');require(review_manifest['dataset_hashes']==hashes(root) and review_manifest['review_receipts_sha256']==sha(root/'review_receipts.jsonl'),'stale review manifest');reviews=index(read_rows(root/'review_receipts.jsonl'),'example_id')
    report=load(report_path);require(report['dataset_hashes']==hashes(root) and report['vocab_sha256']==sha(vocab),'processor report input hashes differ');require(report['model']=='Qwen/Qwen3-VL-4B-Instruct' and report['revision']==revision and re.fullmatch('[0-9a-f]{40}',revision) and report['transformers']=='4.57.3' and report['max_tokens']==max_tokens,'processor model/version/budget mismatch');probes=index(report['results'],'example_id')
    if split=='valid':
        require((root/'plan.json').is_file(),'fixed validation plan required');plan=load(root/'plan.json');validate_primary_plan(plan);require(set(ids)=={s['slot_id'] for s in plan['slots']} and len(ids)==len(plan['slots']),'primary validation release requires every fixed slot; review replacements before release')
    selected=set(ids);new=[];media={};manifest=load(root/'source_manifest.json')
    for k,e in examples.items():
        x=copy.deepcopy(e);x['eligibility']={'sft_ready':False,'reasons':['not_selected_for_release']}
        if k in selected:
            r=records[e['record_id']];v=r['visual'];ev=r['evidence'];d=reviews.get(k);p=probes.get(k)
            require(d is not None and d['decision'] in ('accept_annotation','human_verified'),f'{k}: no accepted review')
            require(d['reviewed_example_sha256']==hash_record(e) and d['record_sha256']==hash_record(r) and d['target_sha256']==hash_record(e['target']),f'{k}: stale review')
            validate_output(e['target'],e,r);require(e['supervision']['status']!='review_required',f'{k}: supervision unresolved')
            if e['family']=='D':require(e['supervision']['status']=='human_verified',f'{k}: verification not reviewed');verified_candidate(e,r,e['target'])
            require(ev['spatial']['status'] in ('available','empty') and ev['protocol']['status']=='available',f'{k}: spatial/protocol evidence incomplete')
            require(p is not None and p['supervised_tokens']>0 and p['input_tokens']>0 and p['visual_tokens']>0 and p['total_tokens']==p['input_tokens']+p['supervised_tokens'] and p['total_tokens']<=max_tokens,f'{k}: failed/missing processor audit')
            if split=='valid':require(p['input_tokens']+max_new_tokens<=max_tokens and p['supervised_tokens']<=max_new_tokens,f'{k}: validation generation budget exceeded')
            m=p['media'];require(m['kind']==v['kind'] and m['width']==v['config']['width'] and m['height']==v['config']['height'],f'{k}: processor media mismatch');h=m['source_sha256'];require(re.fullmatch('[0-9a-f]{64}',h),f'{k}: missing media hash')
            if v['kind']=='video':
                require(all(ev[n]['status'] in ('available','empty') for n in ('actionformer','mstcn')),f'{k}: temporal evidence incomplete');require(ev['spatial'].get('source',{}).get('scope')=='dense',f'{k}: full-recording dense cache required')
                src=manifest['recordings'][r['video_id']].get('dense',{}).get('detector_receipt',{});require(src.get('source_video_sha256')==h,f'{k}: media differs from detector receipt')
                require(v.get('timestamp_status')=='verified_cache' and m['frame_count']==len(v['frames']) and m['source_indices']==[f['source_frame_index'] for f in v['frames']] and m['source_pts']==[f['source_pts'] for f in v['frames']],f'{k}: timestamp audit differs')
            else:
                expected=ev['spatial'].get('source',{}).get('input_image_sha256');require(h==expected if expected else d['media_identity_confirmed'],f'{k}: legacy image cache identity needs independent confirmation')
            media[k]=h;x['eligibility']={'sft_ready':split=='train','reasons':[] if split=='train' else ['validation_only_released']}
        new.append(x)
    out.mkdir(parents=True)
    for n in ('evidence_records.jsonl','source_manifest.json','plan.json','slot_status.jsonl','review_manifest.json','review_receipts.jsonl','review_queue.jsonl'):
        if (root/n).is_file():shutil.copyfile(root/n,out/n)
    jsonl(out/'examples.jsonl',new);dump(out/'released_ids.json',ids);shutil.copyfile(report_path,out/'processor_audit.json')
    m={'status':'released','split':split,'created_utc':datetime.now(timezone.utc).isoformat(),'dataset_hashes':hashes(out),'reviewed_parent_hashes':hashes(root),'review_receipts_sha256':sha(out/'review_receipts.jsonl'),'processor_report_sha256':sha(out/'processor_audit.json'),'model_revision':revision,'vocab_sha256':sha(vocab),'max_tokens':max_tokens,'max_new_tokens':max_new_tokens,'released_ids':ids,'source_media_sha256_by_example':media,'note':'Release attests pipeline readiness and accepted supervision scope, not annotation completeness or model training success.'};dump(out/'release_manifest.json',m);return m

def main():
    p=argparse.ArgumentParser();sub=p.add_subparsers(dest='cmd',required=True)
    a=sub.add_parser('export');a.add_argument('--dataset',type=Path,required=True);a.add_argument('--out',type=Path,required=True)
    a=sub.add_parser('batch-accept',help='record explicitly approved annotation-grounded IDs under a reviewed batch policy');a.add_argument('--dataset',type=Path,required=True);a.add_argument('--ids',type=Path,required=True);a.add_argument('--reviewer',required=True);a.add_argument('--notes',required=True);a.add_argument('--out',type=Path,required=True)
    a=sub.add_parser('apply');a.add_argument('--dataset',type=Path,required=True);a.add_argument('--decisions',type=Path,required=True);a.add_argument('--out',type=Path,required=True)
    a=sub.add_parser('release');a.add_argument('--dataset',type=Path,required=True);a.add_argument('--processor-report',type=Path,required=True);a.add_argument('--ids',type=Path,required=True);a.add_argument('--revision',required=True);a.add_argument('--vocab',type=Path,required=True);a.add_argument('--out',type=Path,required=True);a.add_argument('--max-tokens',type=int,default=32768);a.add_argument('--max-new-tokens',type=int,default=8192)
    a=p.parse_args()
    if a.cmd=='export':require(not a.out.exists(),'refuse overwrite');jsonl(a.out,review_packets(a.dataset))
    elif a.cmd=='batch-accept':
        require(not a.out.exists(),'refuse overwrite');packets=index(review_packets(a.dataset),'example_id');ids=load(a.ids);es,_=tables(a.dataset);require(isinstance(ids,list) and len(ids)==len(set(ids)) and set(ids)<=set(packets),'invalid explicit acceptance IDs');rows=[]
        for k in ids:
            e=es[k];require(e['family']!='D' and e['supervision']['status']!='review_required' and not (e['family']=='E' and not e['target'].get('actions')),'visual review required for '+k);d=packets[k];d.update(decision='accept_annotation',reviewer=a.reviewer,basis='reviewed_batch_policy',notes=a.notes);rows.append(d)
        jsonl(a.out,rows)
    elif a.cmd=='apply':print('review decisions:',apply_review(a.dataset,read_rows(a.decisions),a.out))
    else:print('released:',len(release(a.dataset,a.processor_report,load(a.ids),a.out,a.revision,a.vocab,a.max_tokens,a.max_new_tokens)['released_ids']))
if __name__=='__main__':main()
