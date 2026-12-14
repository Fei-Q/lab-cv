"""Batch inference on precomputed FineBio features; native models, no labels."""
import argparse, gc, importlib.util, tempfile, subprocess
from common import *
import numpy as np
import torch

def load_mstcn(repo,cp,device):
    src=repo/'step_segmentation';spec=importlib.util.spec_from_file_location('finebio_mstcn',src/'MS-TCN2/model.py');module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    mapping={int(i):s for i,s in (line.split(maxsplit=1) for line in (src/'data/mapping.txt').read_text().splitlines() if line.strip())}
    assert set(mapping)==set(range(33)) and mapping[32]=='background'
    config=dict(num_layers_PG=12,num_layers_R=13,num_R=4,num_f_maps=64,dim=2048,num_classes=33)
    model=module.MS_TCN2(**config);model.load_state_dict(torch.load(cp,map_location='cpu',weights_only=True),strict=True);model.to(device).eval()
    return model,mapping,config

def mstcn_one(model,mapping,arr,rec,folder,device):
    T=len(arr);fps=float(Fraction(rec['fps']));d=rec['duration_s']
    with torch.inference_mode():
        out=model(torch.from_numpy(np.asarray(arr).T.copy())[None].to(device));assert out.shape==(5,1,33,T)
        logits=out[-1,0].float();pr=torch.softmax(logits,dim=0);ids=pr.argmax(dim=0).cpu().numpy().astype(np.int16);logits=logits.T.cpu().numpy();probs=pr.T.cpu().numpy()
    assert np.isfinite(logits).all() and np.isfinite(probs).all()
    boundaries=np.flatnonzero(np.r_[True,ids[1:]!=ids[:-1],True]);segments=[]
    for i,(a,b) in enumerate(zip(boundaries[:-1],boundaries[1:])):
        a,b=int(a),int(b);c=int(ids[a]);segments.append({'id':f'mstcn_{i:04d}','type':'procedural_step_candidate','label':mapping[c],'native_class_id':c,'start_s':a/fps,'end_s':min(b/fps,d),'start_frame':a,'end_frame_exclusive':b,'mean_softmax_score':float(probs[a:b,c].mean()),'source_model':'FineBio/MS-TCN++','evidence_status':'model_hypothesis'})
    assert segments[-1]['end_frame_exclusive']==T and all(s['end_s']>s['start_s'] for s in segments)
    folder.mkdir(parents=True,exist_ok=True);tmp=folder/'scores.partial.npz';np.savez_compressed(tmp,frame_class_ids=ids,logits=logits,softmax_scores=probs);tmp.replace(folder/'framewise_scores.npz')
    tmp=folder/'framewise_labels.txt.partial';tmp.write_text('### Frame level recognition: ###\n'+' '.join(mapping[int(i)] for i in ids)+'\n');tmp.replace(folder/'framewise_labels.txt')
    for name,rows in [('segments_all.json',segments),('segments_steps_only.json',[s for s in segments if s['native_class_id']!=32])]:atomic_json(folder/name,{'video_id':rec['video_id'],'source_split':'train','segments':rows})
    return {'num_frames':T,'num_segments':len(segments),'num_non_background_segments':sum(s['native_class_id']!=32 for s in segments)}

def load_af(repo,cp,data,recs,work):
    import yaml
    root=repo/'atomic_operation_detection/actionformer2';os.chdir(root);sys.path.insert(0,str(root));sys.path.insert(0,str(root/'libs/utils'))
    from libs.core import load_config
    from libs.datasets import make_dataset
    from libs.modeling import make_meta_arch
    from libs.utils.inference import inference_multi_prediction_each
    from nms_1d_cpu import softnms
    # Validate native extension API before allocating a model.
    segs=torch.tensor([[0.,1.],[.1,1.1],[2.,3.]]);scores=torch.tensor([.9,.8,.7]);dets=torch.empty((3,3));idx=softnms(segs,scores,dets,.1,.4,.001,2);assert idx.ndim==1 and len(idx)>0
    mappings={h:json.loads((root/'data/annotations'/f'{k}_to_int.json').read_text()) for h,k in [('verb','verb'),('manipulated','object'),('affected','object'),('atomic_operation','atomic_operation')]}
    assert [len(mappings[h]) for h in mappings]==[10,36,36,244];assert all(sorted(m.values())==list(range(len(m))) for m in mappings.values())
    # The released checkpoint has 35 manipulated classes, 36 affected classes and a learned fused operation head.
    saved=torch.load(cp,map_location='cpu',weights_only=False);assert 'state_dict_ema' in saved
    state={k.removeprefix('module.'):v for k,v in saved['state_dict_ema'].items()};del saved
    assert [state[f'cls_head.{i}.cls_head.conv.weight'].shape[0] for i in range(3)]==[10,35,36]
    assert any(k.startswith('op_cls_head.') for k in state) and not any(k.startswith(('op_grpe_net.','refine_op_cls_head.')) for k in state)
    meta={'database':{r['video_id']:{'subset':'train','fps':float(Fraction(r['fps'])),'duration':r['duration_s'],'annotations':[]} for r in recs},'type_info':{h:{'num_classes':n} for h,n in zip(mappings,[10,35,36,244])}}
    atomic_json(work/'actionformer_metadata_no_annotations.json',meta)
    cfg0=yaml.safe_load((root/'configs/finebio_i3d_multi.yaml').read_text());cfg0['val_split']=['train'];cfg0['dataset']['feat_folder']=str(data/'features/i3d_features_atomic_operation_detection_fpv');cfg0['dataset']['json_file']=str(work/'actionformer_metadata_no_annotations.json');cfg0['loader']={'batch_size':1,'num_workers':0}
    cfgfile=work/'actionformer_config.yaml';cfgfile.write_text(yaml.safe_dump(cfg0,sort_keys=False));cfg=load_config(str(cfgfile))
    assert cfg['test_cfg']==M['actionformer_test_cfg'],(cfg['test_cfg'],M['actionformer_test_cfg']);assert cfg['dataset']['feat_stride']==4 and cfg['dataset']['num_frames']==16 and cfg['dataset']['downsample_rate']==1 and cfg['dataset']['default_fps'] is None
    ds=make_dataset(cfg['dataset_name'],False,cfg['val_split'],**cfg['dataset']);assert len(ds)==len(recs);assert ds.num_classes==[10,35,36]
    cfg['model'].update(num_classes=ds.num_classes.copy(),with_op_pred=True,op_pred_method='cls_head',apply_op_graph_modeling=False)
    model=make_meta_arch(cfg['model_name'],**cfg['model']);model.load_state_dict(state,strict=True);del state;gc.collect();model.cuda().eval()
    return model,ds,cfg,{h:{int(i):l for l,i in m.items()} for h,m in mappings.items()},inference_multi_prediction_each

def af_one(model,sample,cfg,maps,infer,rec,folder):
    assert sample['video_id']==rec['video_id'] and sample['segments'] is None and sample['labels'] is None
    assert sample['feats'].shape==(2048,(rec['frame_count']+3)//4) and torch.isfinite(sample['feats']).all()
    with torch.inference_mode():
        points,masks,logits,offsets=model([sample]);decoded=infer(cfg['test_cfg'],model.num_classes,[sample],points,masks,logits,[offsets]*len(logits))
    assert len(decoded)==4;rows=[];counts={};duration=rec['duration_s']
    for head,results in zip(maps,decoded):
        assert len(results)==1;item=results[0];segments=item['segments'].detach().cpu().numpy();labels=item['labels'].detach().cpu().numpy();scores=item['scores'].detach().cpu().numpy();assert len(segments)==len(labels)==len(scores)
        assert len(scores)<=cfg['test_cfg']['max_seg_num'];valid=0
        for j,(seg,cls,score) in enumerate(zip(segments,labels,scores)):
            s,e=map(float,seg);cls=int(cls);score=float(score);assert np.isfinite([s,e,score]).all() and cls in maps[head];assert cls<{'verb':10,'manipulated':35,'affected':36,'atomic_operation':244}[head];assert -1e-4<=s<=e<=duration+1e-4,(s,e,duration)
            ok=e>s;valid+=ok
            rows.append({'candidate_id':f'actionformer_{head}_{j:04d}','recording_id':rec['video_id'],'candidate_type':head+'_candidate','prediction_head':head,'label_native':maps[head][cls],'native_class_id':cls,'start_s':s,'end_s':e,'score_native':score,'score_calibrated':False,'temporal_interval_valid':bool(ok),'boundary_degenerate':not ok,'source_model':'FineBio pretrained ActionFormer','source_checkpoint':'actionformer.pth.tar','source_feature_type':'FineBio I3D atomic-operation RGB+flow, width16 stride4','source_mode':'learned_operation_head' if head=='atomic_operation' else 'native_head','status':'unverified_cv_prediction'})
        counts[head]={'count':len(scores),'temporally_valid':valid,'boundary_degenerate':len(scores)-valid,'at_native_cap':len(scores)==cfg['test_cfg']['max_seg_num']}
    rows.sort(key=lambda r:(r['start_s'],r['end_s'],r['prediction_head'],-r['score_native']));atomic_json(folder/'candidates_all.json',rows);return {'heads':counts,'raw_candidate_count':len(rows),'feature_timesteps':sample['feats'].shape[1]}

def main():
    p=argparse.ArgumentParser();p.add_argument('--data',type=Path,required=True);p.add_argument('--repo',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--scope',choices=['smoke','full'],required=True);p.add_argument('--model',choices=['mstcn','actionformer'],required=True);p.add_argument('--device',choices=['cpu','cuda'],default='cuda');a=p.parse_args()
    a.data,a.repo,a.out=(x.resolve() for x in (a.data,a.repo,a.out));torch.set_num_threads(2);torch.manual_seed(42);assert a.device=='cpu' or torch.cuda.is_available();assert a.model!='actionformer' or a.device=='cuda'
    recs,_=select(a.scope);cp,ch=checkpoint(a.data,a.model);out=a.out/a.model;out.mkdir(parents=True,exist_ok=True)
    files=['framewise_scores.npz','framewise_labels.txt','segments_all.json','segments_steps_only.json','run_manifest.json'] if a.model=='mstcn' else ['candidates_all.json','run_manifest.json']
    fp,prov=environment_fingerprint(a.model,a.repo,ch,{'device':a.device,'test_cfg':M['actionformer_test_cfg'] if a.model=='actionformer' else None});atomic_json(out/'environment.json',prov)
    if a.scope=='full':
        for r in select('smoke')[0]:
            if not resume(out/r['video_id'],r['video_id'],sha(feature_path(a.data,a.model,r)),fp,files):raise RuntimeError('Run and inspect smoke first')
    if a.model=='mstcn':model,mapping,cfg=load_mstcn(a.repo,cp,a.device)
    else:
        work=out/'_work';work.mkdir(exist_ok=True);model,ds,cfg,maps,infer=load_af(a.repo,cp,a.data,recs,work)
    for i,r in enumerate(recs):
        vid=r['video_id'];folder=out/vid;f,arr=feature(a.data,a.model,r);h=sha(f)
        if resume(folder,vid,h,fp,files):print('SKIP',a.model,vid,flush=True);continue
        t=time.perf_counter()
        if a.model=='mstcn':stats=mstcn_one(model,mapping,arr,r,folder,a.device)
        else:stats=af_one(model,ds[i],cfg,maps,infer,r,folder)
        if a.device=='cuda':torch.cuda.synchronize()
        elapsed=time.perf_counter()-t
        atomic_json(folder/'run_manifest.json',{'recording_id':vid,'source_split':'train','source_annotations_used_for_inference':False,'checkpoint_sha256':ch,'feature_sha256':h,'run_fingerprint':fp,'finebio_commit':COMMIT,'timebase':r,'configuration':cfg if a.model=='mstcn' else {'test_cfg':cfg['test_cfg'],'feat_stride':4,'feat_num_frames':16,'learned_operation_head':True,'model':cfg['model']},'elapsed_s':elapsed,**stats})
        receipt(folder,vid,h,fp,files,elapsed);print('OK',a.model,vid,round(elapsed,2),'s',flush=True)
if __name__=='__main__':main()
