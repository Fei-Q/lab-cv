import argparse
from common import *
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',required=True);p.add_argument('--run',default='stage1');a=p.parse_args()
    stage=paths(a.root)[0]/'runs'/a.run/'preflight'
    db=db_open(stage/'results.sqlite');get=upstream(a.root);out={}
    for m,t,c,s,data in db.execute('SELECT model,task,condition,status,data FROM results'):
        r=json.loads(data);group=out.setdefault(f'{m}/{t}/{c}',[])
        group.append({'id':r['eval_key'],'status':s,'parsed':get(t).parse_record(dict(r)).get('pred_parse_ok',False),'raw_response':r.get('raw_response'),'error':r.get('error'),'seconds':r.get('seconds'),'generation_cap_hit':r.get('generation_cap_hit'),'peak_allocated_gib':r.get('peak_allocated_gib'),'batch_size':r.get('batch_size'),'video_grid_thw':r.get('video_grid_thw'),'frame_timestamps_s':r.get('frame_timestamps_s')})
    write_json(stage/'diagnostics.json',out)
    for k,rr in out.items():print(k,'runtime ok',sum(r['status']=='ok' for r in rr),'parsed',sum(r['parsed'] for r in rr),'of',len(rr),'peak GiB',max((r['peak_allocated_gib'] or 0 for r in rr),default=0))
    print(stage/'diagnostics.json')
