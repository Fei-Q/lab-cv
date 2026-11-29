"""Construct a test-only inference manifest from verified dense video headers and image identity metadata."""
import argparse,hashlib,json
from fractions import Fraction
from pathlib import Path
ROOT=Path(__file__).resolve().parent

def read(p):return json.loads(p.read_text())
def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(4*1024*1024),b''):h.update(b)
    return h.hexdigest()
def write(p,s):
    if p.exists() and p.read_text()!=s:raise RuntimeError(f'Existing manifest/asset list differs: {p}')
    if not p.exists():p.write_text(s)
def main():
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);a=p.parse_args();plan=read(ROOT.parent/'dense_manifest.json');base=read(ROOT.parent/'input_manifest.json');ims=read(ROOT/'image_metadata.json');recs=[]
    for row in plan['splits']['test']:
        vid=row['video_id'];f=a.out/'test'/'detections'/vid;r=read(f/'receipt.json');assert r['split']=='test' and r['video_id']==vid and sha(f/'data.npz')==r['data_sha256'];x=r['timebase'];assert x['video_id']==vid;recs.append({k:x[k] for k in ('video_id','fps','duration_s','frame_count','timebase_source')})
    byid={r['video_id']:r for r in recs};images=[]
    for i in ims['images']:
        r=byid[i['video_id']];assert 0<=i['frame_number']<=r['frame_count'];images.append({**i,'fps_reported':r['fps'],'approx_frame_time_s':i['frame_number']/float(Fraction(r['fps'])),'timebase_frame_origin_uncertain':True})
    assert len(recs)==35 and len(images)==213
    smoke=[]
    for participant in ('P03','P13','P28'):
        smoke.append(next(i for i in images if i['video_id'].startswith(participant)))
    m={**base,'split':'test','source_sha256':{'test_image_metadata.json':sha(ROOT/'image_metadata.json'),'v1_test_fpv.json':ims['source_sha256'],'dense_manifest.json':sha(ROOT.parent/'dense_manifest.json')},'recordings':recs,'images':images,'smoke_recordings':[i['video_id'] for i in smoke],'smoke_images':[i['file_name'] for i in smoke],'checkpoint_sha256_known':plan['checkpoint_hashes'],'selection_note':'Official test split, verified raw video metadata, COCO image identity metadata only; no test targets used.'}
    write(ROOT/'input_manifest.json',json.dumps(m,indent=2)+'\n')
    for scope in ('smoke','full'):
        vids=[r['video_id'] for r in recs] if scope=='full' else m['smoke_recordings'];im=images if scope=='full' else smoke
        assets=['ckpts/'+k for k in m['checkpoints']]+[f'features/i3d_features_{head}_fpv/{v}.npy' for head in ('step_segmentation','atomic_operation_detection') for v in vids]+['object_detection_images/'+i['file_name'] for i in im]
        write(ROOT/f'assets_{scope}.txt','\n'.join(assets)+'\n')
    print('Test inference manifest:',len(recs),'videos,',len(images),'images; no annotation targets.')
if __name__=='__main__':main()
