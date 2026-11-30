#!/usr/bin/env python3
"""Read-only v2.10 host audit: cache receipts, actual media, draft invariants and P0 planning.
Never starts inference/training, edits datasets, approves review, or creates release receipts.
"""
import argparse, collections, json, math, sys
from pathlib import Path
from build import Dense, load, sha
from data import require, safe_media
from materialize_dataset import ids_for
from release_dataset import tables, hashes


def compare_drafts(previous, current):
    old,ro=tables(previous);new,rn=tables(current)
    failures=[];frame_changes=[]
    if set(old)!=set(new):failures.append({'missing_ids':sorted(set(old)-set(new)), 'extra_ids':sorted(set(new)-set(old))})
    for k in sorted(set(old)&set(new)):
        a,b=old[k],new[k];x,y=ro[a['record_id']],rn[b['record_id']]
        changed=[n for n in ('record_id','family','variant','split','question','requested_components','target','supervision') if a[n]!=b[n]]
        changed += ['record.'+n for n in ('video_id','protocol_id','window') if x[n]!=y[n]]
        changed += ['visual.'+n for n in ('kind','source_file','config') if x['visual'][n]!=y['visual'][n]]
        changed += ['evidence.'+n for n in ('actionformer','mstcn','protocol') if x['evidence'][n]!=y['evidence'][n]]
        if changed:failures.append({'example_id':k,'changed':changed})
        old_idx=[f['sample_index_8fps'] for f in x['visual'].get('frames',[])];new_idx=[f['sample_index_8fps'] for f in y['visual'].get('frames',[])]
        if old_idx!=new_idx:frame_changes.append({'example_id':k,'old_sample_indices':old_idx,'new_sample_indices':new_idx})
    return {'unchanged_supervision_and_temporal_context':not failures,'differences':failures,'sample_lattice_changes_requiring_inspection':frame_changes,'previous_hashes':hashes(previous)}


def estimate(r):
    v=r['visual'];w,h=v['config']['width'],v['config']['height']
    require(w%32==0 and h%32==0,'invalid visual grid')
    n=1 if v['kind']=='image' else len(v['frames']);require(n>0,'no frames')
    return (w//32)*(h//32)*(1 if v['kind']=='image' else math.ceil(n/2))


def p0_plan(rows, examples, records, limit=12):
    """Select using shapes and task coverage only, not cache availability or scores."""
    groups=collections.defaultdict(list)
    for k,e in examples.items():
        if e['split']!='train':continue
        group='F_'+e['variant'] if e['family']=='F' else e['family'];groups[group].append(k)
    key=lambda k:(-rows[k]['estimated_visual_tokens'],k)
    wanted=[];seen=set()
    for group in ('A','B','C','D','E','F_local','F_global'):
        if groups[group]:
            k=min(groups[group],key=key);wanted.append(k);seen.add(records[examples[k]['record_id']]['video_id'])
    for k in sorted((k for k in examples if examples[k]['split']=='train' and k not in wanted),key=key):
        if len(wanted)>=limit:break
        v=records[examples[k]['record_id']]['video_id']
        if v not in seen:wanted.append(k);seen.add(v)
    for k in sorted((k for k in examples if examples[k]['split']=='train' and k not in wanted),key=key):
        if len(wanted)>=limit:break
        wanted.append(k)
    # Highest visual load first for early mechanical failure detection. Actual text lengths unknown.
    wanted.sort(key=key)
    covered={('F_'+examples[k]['variant'] if examples[k]['family']=='F' else examples[k]['family']) for k in wanted}
    missing=sorted(set(('A','B','C','D','E','F_local','F_global'))-covered)
    return {'proposed_ids':wanted,'missing_task_groups':missing,'blocking_ids':[k for k in wanted if rows[k]['blockers']], 'all_selected_inputs_verified':len(wanted)>=6 and not missing and all(not rows[k]['blockers'] for k in wanted),'note':'Mechanical P0 proposal, not release or authorization. Visual-token estimates only; actual processor must measure full sequence. Legacy image identity and review gates still apply for release.'}


def audit(dataset,source,video_dir,image_dir,dense_root,split,previous=None):
    require(sys.flags.optimize==0,'Dense adapter assertions required; do not run Python -O')
    es,rs=tables(dataset);manifest=load(dataset/'source_manifest.json');meta=load(source/'annotations_verb.json');allowed=set(ids_for(meta,split));require(manifest['split']==split and all(e['split']==split and rs[e['record_id']]['split']==split and rs[e['record_id']]['video_id'] in allowed for e in es.values()),'split mismatch')
    ns=load(source/'finebio_vocabulary_v1.json')['namespaces'];classes=[k for k,v in sorted(ns['coco_category'].items(),key=lambda x:x[1])]
    for name,h in manifest['metadata_sources'].items():require(sha(source/name)==h,'source hash differs: '+name)
    vids=sorted({rs[e['record_id']]['video_id'] for e in es.values() if rs[e['record_id']]['visual']['kind']=='video'})
    cache={};rows={};dense_receipts={};track_receipts={};frame_maps={};video_hashes={}
    requested=collections.defaultdict(set)
    for e in es.values():
        r=rs[e['record_id']]
        if r['visual']['kind']=='video':requested[r['video_id']].update(f['sample_index_8fps'] for f in r['visual']['frames'])
    for v in vids:
        result={'detector':'missing','tracker':'missing','media':'missing'};cache[v]=result
        try:
            p=safe_media(video_dir,v+'.mp4');video_hashes[v]=sha(p);result['media']='hashed'
        except (ValueError,OSError) as exc:result['media_error']=str(exc)
        try:
            folder=dense_root/split/'detections'/v
            if not (folder/'receipt.json').is_file():
                if (folder/'data.npz').exists():result['detector']='partial_no_receipt'
                continue
            require((dense_root/'detector_provenance.json').is_file(),'missing detector root provenance')
            d=Dense(dense_root,v,classes,meta['database'][v],split=split);require(d.det is not None,'missing detector')
            dr,z=d.det;result['detector']='verified';result['frames']=dr['n_frames'];result['candidates']=dr['n_candidates'];result['detector_data_sha256']=dr['data_sha256'];dense_receipts[v]=dr
            frame_maps[v]={k:d.frame(k) for k in requested[v] if 0<=k<dr['n_frames']}
            if d.track:
                require((dense_root/'tracker_provenance.json').is_file(),'missing tracker root provenance');result['tracker']='verified';result['track_observations']=d.track[0]['n_tracks_observations'];track_receipts[v]=d.track[0]
            elif (dense_root/split/'tracks'/v/'data.npz').exists():result['tracker']='partial_no_receipt'
            if v in video_hashes:result['media']='hash_matched' if video_hashes[v]==dr['source_video_sha256'] else 'hash_mismatch'
        except (ValueError,AssertionError,KeyError,IndexError,TypeError,OSError) as exc:
            result['detector']='invalid_or_inconsistent_cache';result['cache_error']=str(exc) or type(exc).__name__
    for k,e in es.items():
        r=rs[e['record_id']];v=r['visual'];ev=r['evidence'];vid=r['video_id'];b=[];notes=[]
        if ev['spatial']['status'] not in ('available','empty'):b.append('spatial_evidence_incomplete')
        if ev['protocol']['status']!='available':b.append('protocol_incomplete')
        if v['kind']=='video':
            c=cache[vid];dr=dense_receipts.get(vid);media=c['media']
            if c['detector']!='verified':b.append('dense_cache_'+c['detector'])
            if media!='hash_matched':b.append('video_media_'+media)
            if c['tracker']!='verified':notes.append('optional_tracking_'+c['tracker'])
            if any(ev[n]['status'] not in ('available','empty') for n in ('actionformer','mstcn')):b.append('temporal_evidence_incomplete')
            if ev['spatial'].get('source',{}).get('scope')!='dense' or v.get('timestamp_status')!='verified_cache':b.append('draft_not_dense_materialized')
            elif dr:
                bound=manifest['recordings'][vid].get('dense',{}).get('detector_receipt')
                if bound!=dr:b.append('draft_detector_receipt_mismatch')
                old_track=manifest['recordings'][vid].get('dense',{}).get('tracker_receipt')
                if old_track is not None and old_track!=track_receipts.get(vid):b.append('draft_tracker_receipt_mismatch')
                elif old_track is None and vid in track_receipts:notes.append('tracking_available_not_materialized')
                for f in v['frames']:
                    f2=frame_maps[vid].get(f['sample_index_8fps'])
                    if not f2 or any(f.get(n)!=f2[n] for n in ('source_frame_index','source_pts','time_base','actual_time_s')):
                        b.append('draft_frame_cache_mismatch');break
        else:
            try:
                p=safe_media(image_dir,v['source_file']);h=sha(p);expected=ev['spatial'].get('source',{}).get('input_image_sha256');media='hash_matched' if expected==h else 'identity_unverified' if not expected else 'hash_mismatch'
                if media=='hash_mismatch':b.append('image_hash_mismatch')
                elif media=='identity_unverified':notes.append('legacy_image_identity_requires_independent_confirmation')
            except (ValueError,OSError):media='missing';b.append('image_media_missing')
        rows[k]={'family':e['family'],'variant':e['variant'],'video_id':vid,'estimated_visual_tokens':estimate(r),'media_status':media,'blockers':b,'notes':notes,'supervision_status':e['supervision']['status']}
    return {'status':'read_only_preflight_not_release','split':split,'dataset_hashes':hashes(dataset),'vocab_sha256':sha(source/'finebio_vocabulary_v1.json'),'n_examples':len(es),'n_video_recordings':len(vids),'detector_status_counts':dict(collections.Counter(x['detector'] for x in cache.values())),'tracker_status_counts':dict(collections.Counter(x['tracker'] for x in cache.values())),'input_verified_examples':sum(not r['blockers'] for r in rows.values()),'blocker_counts':dict(collections.Counter(b for r in rows.values() for b in r['blockers'])),'recordings':cache,'examples':rows,'p0_proposal':p0_plan(rows,es,rs) if split=='train' else None,'comparison':compare_drafts(previous,dataset) if previous else None,'note':'Cache receipts and media identity checked; actual decoded frame/processor execution and review remain separate. Does not authorize GPU or release.'}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('dataset','source','video-dir','image-dir','dense-root','out'):p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--split',choices=['train','valid'],required=True);p.add_argument('--previous',type=Path);a=p.parse_args();require(not a.out.exists(),'refuse overwrite')
    result=audit(a.dataset,a.source,a.video_dir,a.image_dir,a.dense_root,a.split,a.previous);a.out.parent.mkdir(parents=True,exist_ok=True);a.out.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n');print(json.dumps({k:result[k] for k in ('split','n_examples','n_video_recordings','detector_status_counts','tracker_status_counts','input_verified_examples','blocker_counts','p0_proposal')},indent=2))
if __name__=='__main__':main()
