#!/usr/bin/env python3
"""Run two native FineBio temporal specialists on one authorized validation recording.
Requires original specialist package and its temporal environment. Precomputed I3D inputs.
"""
from pathlib import Path
import argparse,json,subprocess,sys,os,time,hashlib,zipfile

def main():
    p=argparse.ArgumentParser();p.add_argument('--runner',type=Path,default=Path(__file__).resolve().parent/'third_party/specialist_runner');p.add_argument('--manifest',type=Path,required=True);p.add_argument('--finebio-repo',type=Path,required=True);p.add_argument('--data',type=Path,required=True);p.add_argument('--inventory',type=Path,required=True);p.add_argument('--recording',required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    runner,repo,data,inv,out=[x.resolve() for x in (a.runner,a.finebio_repo,a.data,a.inventory,a.out)]
    if out.exists():raise FileExistsError('Use a new output directory; prior inference artifacts must be preserved')
    os.environ['LABCV_SPECIALIST_MANIFEST']=str(a.manifest.expanduser().resolve())
    sys.path.insert(0,str(runner));import common as c;import temporal as t;import torch
    if not torch.cuda.is_available():raise RuntimeError('CUDA required by ActionFormer')
    if subprocess.check_output(['git','-C',str(repo),'rev-parse','HEAD'],text=True).strip()!=c.COMMIT:raise ValueError('Wrong FineBio revision')
    c.verify_finebio_checkout(repo)
    official={x.removesuffix('.txt') for x in (repo/'step_segmentation/data/splits/valid.bundle').read_text().split()} if (repo/'step_segmentation/data/splits/valid.bundle').exists() else None
    d=json.loads(inv.read_text());d=d.get('recordings',d);r=d[a.recording]
    if r['split']!='valid' or (official is not None and a.recording not in official):raise ValueError('Not an official validation recording')
    rec={'video_id':a.recording,'fps':'30000/1001','duration_s':r.get('duration',r.get('duration_s')),'frame_count':r.get('n',r.get('native_frames'))}
    out.mkdir(parents=True);torch.manual_seed(42);torch.set_num_threads(2)
    # The upstream reusable function writes a hardcoded train split, correct metadata only.
    ms_cp,ms_hash=c.checkpoint(data,'mstcn');af_cp,af_hash=c.checkpoint(data,'actionformer');mp,ma=c.feature(data,'mstcn',rec);ap,_=c.feature(data,'actionformer',rec)
    start=time.monotonic();model,mapping,cfg=t.load_mstcn(repo,ms_cp,'cuda');ms=out/'mstcn';ms_stats=t.mstcn_one(model,mapping,ma,rec,ms,'cuda');del model;torch.cuda.empty_cache()
    for name in ('segments_all.json','segments_steps_only.json'):
        path=ms/name;o=json.loads(path.read_text());o['source_split']='valid';c.atomic_json(path,o)
    ms_seconds=time.monotonic()-start
    # The original loader calls its annotation-free metadata subset "train". This is an
    # internal selector only; the actual validation identity above and receipt are retained.
    work=out/'af_work';work.mkdir();start=time.monotonic();model,ds,cfg,maps,infer=t.load_af(repo,af_cp,data,[rec],work);af=out/'actionformer';af.mkdir();stats=t.af_one(model,ds[0],cfg,maps,infer,rec,af);torch.cuda.synchronize();af_seconds=time.monotonic()-start
    c.atomic_json(out/'run_metadata.json',{'recording':a.recording,'actual_split':'valid','feature_extraction':'precomputed FineBio I3D','reference_annotations_used':False,'finebio_commit':c.COMMIT,'checkpoint_sha256':{'mstcn':ms_hash,'actionformer':af_hash},'feature_sha256':{'mstcn':c.sha(mp),'actionformer':c.sha(ap)},'ms_seconds':ms_seconds,'af_seconds':af_seconds,'ms_stats':ms_stats,'af_stats':stats,'gpu':torch.cuda.get_device_name(0),'torch':str(torch.__version__),'cuda':torch.version.cuda,'actionformer_test_cfg':cfg['test_cfg']})
    print('Fresh specialist predictions saved:',out)
if __name__=='__main__':main()
