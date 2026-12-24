import argparse,collections,subprocess,shutil
from common import *
def audit(root,tasks,check_media=False,probe=False):
    out={'tasks':{},'errors':[],'media_checked':check_media,'probe':probe};seen=set()
    for t in tasks:
        rr=rows(root,t);duration=[]
        for r in rr:
            p=Path(r['_video_abs']);seen.add(p)
            if t!='pmd':
                s,e=float(r['video_start']),float(r['video_end'])
                if not 0<=s<e:out['errors'].append(f'{key(r)} invalid time range')
                duration.append(e-s)
            else:duration.append(float(r['duration_s']))
            if check_media and (not p.is_file() or p.stat().st_size==0):out['errors'].append(f'{key(r)} missing/empty {p}')
        d={'cases':len(rr),'unique_videos':len({r['video_path'] for r in rr}),'duration_s_min':min(duration),'duration_s_max':max(duration),
           'by_subset':dict(collections.Counter(str(r.get('subset','PMD')) for r in rr)),
           'by_view':dict(collections.Counter(str(r.get('view_role','unspecified')) for r in rr)),
           'protocols':len({r.get('protocol_title') for r in rr if r.get('protocol_title')})}
        if t=='pmd':d.update(labels=dict(collections.Counter(r['target_binary'] for r in rr)),types=dict(collections.Counter(r['mistake_type'] for r in rr)),needs_review=sum(bool(r.get('needs_review')) for r in rr))
        else:
            cc=controls(root,t);d['controls']=len(cc);d['control_unique_source_clips']=len({r['clip_id'] for r,_ in cc})
            d['control_pairs']=[{'source':key(r),'donor':key(s),'source_target':semantic_target(t,r),'donor_target':semantic_target(t,s)} for r,s in cc]
            if t=='monitor_next_step':d['history']=dict(collections.Counter(r['history_variant'] for r in rr));d['advance']=dict(collections.Counter(str(r['target_advances_step']) for r in rr))
        out['tasks'][t]=d
    out['unique_media']=len(seen)
    if check_media and probe:
        if not shutil.which('ffprobe'):raise RuntimeError('Install ffmpeg/ffprobe first')
        durations={}
        for path in sorted(seen):
            try:
                z=subprocess.check_output(['ffprobe','-v','error','-select_streams','v:0','-show_entries','format=duration','-of','default=nw=1:nk=1',str(path)],text=True,timeout=30)
                durations[path]=float(z.strip())
            except Exception as e:out['errors'].append(f'probe {path}: {e}')
        for t in tasks:
            for r in rows(root,t):
                path=Path(r['_video_abs'])
                if t!='pmd' and path in durations and r['video_end']>durations[path]+.25:out['errors'].append(f'{key(r)} end exceeds duration: {r["video_end"]} > {durations[path]}')
    return out
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',required=True);p.add_argument('--tasks',nargs='+',choices=TASKS,default=TASKS);p.add_argument('--metadata-only',action='store_true');p.add_argument('--probe',action='store_true')
    a=p.parse_args();r=audit(a.root,a.tasks,not a.metadata_only,a.probe);write_json(paths(a.root)[0]/'audit.json',r);print(json.dumps(r,indent=2));raise SystemExit(bool(r['errors']))
