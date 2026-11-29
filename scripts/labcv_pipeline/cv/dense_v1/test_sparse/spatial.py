"""Spatial batch inference. Use exact source JPEGs, no reference boxes or triplets."""
import argparse, math, subprocess, shutil, ast
from common import *
import numpy as np
import torch
from PIL import Image

def prepare_hand(repo,work):
    # Copy official demo, never modify the pinned source tree. Explicitly force the same reference backend used in the validation audit.
    src=repo/'manipulated_affected_object_detection/DINO_ver';dest=work/'hand_src';shutil.copytree(src,dest,dirs_exist_ok=True)
    p=dest/'models/dino/ops/functions/ms_deform_attn_func.py';s=p.read_text();old='import MultiScaleDeformableAttention as MSDA';assert old in s;s=s.replace(old,'MSDA = None  # Lab-CV: force official reference forward',1)
    old='''        output = MSDA.ms_deform_attn_forward(
            value, value_spatial_shapes, value_level_start_index, sampling_locations, attention_weights, ctx.im2col_step)'''
    new='''        output = ms_deform_attn_core_pytorch(value, value_spatial_shapes, sampling_locations, attention_weights)'''
    assert old in s;s=s.replace(old,new,1);ast.parse(s);p.write_text(s)
    p=dest/'demo_finebio.py';s=p.read_text();assert 'def main(args):' in s;s=s.replace('def main(args):','@torch.inference_mode()\ndef main(args):',1);s=s.replace('imglist = os.listdir(args.image_dir)','imglist = sorted(os.listdir(args.image_dir))',1)
    assert '        # visualization\n' in s
    s=s.replace('        # visualization\n','''        # Lab-CV export native post-threshold arrays, without GT or visualizations.
        output_json = os.path.join(args.output_dir, Path(im_file).stem + '.json')
        info = {'image_file': os.path.basename(im_file), 'image_size_wh': [int(w), int(h)],
            'model': 'FineBio modified DINO hand-object detector',
            'native_columns': ['x1','y1','x2','y2','score','hand_state','magnitude','direction_dx','direction_dy','manipulated_state','affecting_state','affected_state'],
            'native_threshold_hand': float(args.thres_hand), 'native_threshold_object': float(args.thres_obj),
            'native_detections_by_class': {str(k): v.tolist() for k,v in dets.items()},
            'source_annotations_used_for_inference': False, 'model_weights_unmodified': True,
            'deformable_attention_backend': 'official FineBio pure PyTorch reference forward',
            'relations': 'native states and offsets only; no relationship verified'}
        with open(output_json + '.partial', 'w') as out:
            json.dump(info, out, allow_nan=False)
        os.replace(output_json + '.partial', output_json)
        print('EXPORTED',os.path.basename(im_file),flush=True)
        continue

        # visualization
''',1);ast.parse(s);p.write_text(s)
    return dest

def load_detector(mmdet,model,cp):
    from mmengine.config import Config
    from mmdet.apis import init_detector
    config=mmdet/('configs/dino/dino-4scale_r50_8xb2-12e_finebio.py' if model=='dino' else 'configs/deformable_detr/deformable-detr-refine-twostage_r50_16xb2-50e_finebio.py');cfg=Config.fromfile(str(config));cfg.load_from=None
    assert tuple(cfg.metainfo['classes'])==tuple(M['classes']);assert cfg.model.bbox_head.num_classes==35
    detector=init_detector(cfg,str(cp),device='cuda:0');raw=torch.load(cp,map_location='cpu',weights_only=False);state=raw.get('state_dict',raw.get('model',raw));state={k.removeprefix('module.'):v for k,v in state.items()};actual=detector.state_dict();missing=set(actual)-set(state);unexpected=set(state)-set(actual);mismatches=[k for k in set(actual)&set(state) if actual[k].shape!=state[k].shape];assert not (missing&set(dict(detector.named_parameters()))) and not mismatches,(missing,mismatches)
    audit={'missing_keys':sorted(missing),'unexpected_keys':sorted(unexpected),'shape_mismatches':mismatches,'native_head_classes':35,'resolved_config':cfg.pretty_text};detector.dataset_meta=dict(classes=tuple(M['classes']));detector.eval();del raw,state
    return detector,audit

def detect(model,image):
    from mmdet.apis import inference_detector
    with torch.inference_mode():pred=inference_detector(model,str(image))
    x=pred.pred_instances;b=x.bboxes.detach().cpu().numpy();s=x.scores.detach().cpu().numpy();l=x.labels.detach().cpu().numpy();assert len(b)==len(s)==len(l) and np.isfinite(b).all() and np.isfinite(s).all() and all(0<=int(k)<35 for k in l)
    return {'native_candidate_count':len(s),'predictions':[{'native_candidate_index':j,'class_id_zero_based':int(k),'category_id_coco':int(k)+1,'class_name':M['classes'][int(k)],'bbox_xyxy_px':list(map(float,box)),'score_native':float(score),'verified':False} for j,(box,score,k) in enumerate(zip(b,s,l))],'postprocessing':'native MMDetection inference_detector','calibrated_scores':False}

def main():
    p=argparse.ArgumentParser();p.add_argument('--data',type=Path,required=True);p.add_argument('--repo',type=Path,required=True);p.add_argument('--mmdet',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--scope',choices=['smoke','full'],required=True);p.add_argument('--model',choices=['dino','deformable_detr','hand_object_dino'],required=True);a=p.parse_args();a.data,a.repo,a.mmdet,a.out=(x.resolve() for x in (a.data,a.repo,a.mmdet,a.out));assert torch.cuda.is_available();torch.manual_seed(42);torch.set_num_threads(2)
    _,imgs=select(a.scope);cp,ch=checkpoint(a.data,a.model);out=a.out/a.model;out.mkdir(parents=True,exist_ok=True);files=['prediction.json'];hand=a.model=='hand_object_dino'
    if not hand:
        rev=subprocess.check_output(['git','-C',str(a.mmdet),'rev-parse','HEAD'],text=True).strip();assert rev=='44ebd17b145c2372c4b700bfb9cb20dbd28ab64a',rev
        # Hash both copied FineBio configs and their pinned base checkout identity.
        extra={'mmdet_commit':rev,'config_hashes':{p.name:sha(p) for p in [a.mmdet/'configs/dino/dino-4scale_r50_8xb2-12e_finebio.py',a.mmdet/'configs/deformable_detr/deformable-detr-refine-twostage_r50_16xb2-50e_finebio.py']}}
    else:extra={'backend':'forced official reference forward','threshold_hand':0.1,'threshold_object':0.1,'seed':42,'amp':False,'options':['dn_scalar=100','dn_label_coef=1.0','dn_bbox_coef=1.0']}
    fp,prov=environment_fingerprint(a.model,a.repo,ch,extra);atomic_json(out/'environment.json',prov)
    def image_info(i):
        image=a.data/'object_detection_images'/i['file_name'];folder=out/i['video_id']/Path(i['file_name']).stem;h=sha(image)
        return image,folder,h
    if a.scope=='full':
        for i in select('smoke')[1]:
            image,folder,h=image_info(i)
            if not resume(folder,i['file_name'],h,fp,files):raise RuntimeError('Run and inspect smoke first')
    pending=[]
    for i in imgs:
        image,folder,h=image_info(i)
        if resume(folder,i['file_name'],h,fp,files):print('SKIP',a.model,i['file_name'],flush=True);continue
        with Image.open(image) as im:assert list(im.size)==i['image_size'];im.verify()
        pending.append((i,image,folder,h))
    if not pending:return
    def finalize(i,folder,h,d,elapsed):
        assert d.get('image_file',i['file_name'])==i['file_name']
        d.update({'model_id':a.model,'image_file':i['file_name'],'image_id':i['image_id'],'video_id':i['video_id'],'source_split':'test','frame_number':i['frame_number'],'fps_reported':i['fps_reported'],'approx_frame_time_s':i['approx_frame_time_s'],'timebase_frame_origin_uncertain':True,'original_image_size':i['image_size'],'checkpoint_sha256':ch,'input_image_sha256':h,'finebio_commit':COMMIT,'run_fingerprint':fp,'source_annotations_used_for_inference':False})
        atomic_json(folder/'prediction.json',d);receipt(folder,i['file_name'],h,fp,files,elapsed);print('OK',a.model,i['file_name'],flush=True)
    if not hand:
        model,audit=load_detector(a.mmdet,a.model,cp);atomic_json(out/'checkpoint_audit.json',audit)
        for i,image,folder,h in pending:
            t=time.perf_counter();d=detect(model,image);torch.cuda.synchronize();finalize(i,folder,h,d,time.perf_counter()-t)
    else:
        # Persistent raw exports survive an interrupted VM/run; recover only when the
        # fingerprint and input-image hashes agree. One model load for remaining images.
        work=out/'_hand_work'/fp;work.mkdir(parents=True,exist_ok=True);raw=work/'raw';raw.mkdir(exist_ok=True)
        expected=work/'input_hashes.json';old=json.loads(expected.read_text()) if expected.exists() else {}
        for i,image,folder,h in pending:
            if i['file_name'] in old and old[i['file_name']]!=h:raise RuntimeError('Hand staging input changed; use a new output directory')
            old[i['file_name']]=h
        atomic_json(expected,old)
        def recover(items):
            remaining=[]
            for i,image,folder,h in items:
                f=raw/(Path(i['file_name']).stem+'.json')
                if not f.exists():remaining.append((i,image,folder,h));continue
                d=json.loads(f.read_text());assert d['image_size_wh']==i['image_size'] and d['model_weights_unmodified'] and d['native_threshold_hand']==.1 and d['native_threshold_object']==.1
                for k,rows in d['native_detections_by_class'].items():assert k in M['classes'] and all(len(r)==12 and all(math.isfinite(x) for x in r) for r in rows)
                finalize(i,folder,h,d,None)
            return remaining
        pending=recover(pending)
        if not pending:return
        src=prepare_hand(a.repo,work);stage=work/'images';stage.mkdir(exist_ok=True)
        for existing in stage.iterdir():
            if not existing.is_symlink():raise RuntimeError(f'Unexpected file in staging: {existing}')
            existing.unlink()
        for i,image,folder,h in pending:(stage/i['file_name']).symlink_to(image)
        cmd=[sys.executable,'demo_finebio.py','--output_dir',str(raw),'-c','config/DINO/DINO_4scale.py','--image_dir',str(stage),'--ckpt_path',str(cp),'--device','cuda','--num_workers','0','--use_manipulatedstate','--predict_affectedobj','--use_affectedstate','--options','dn_scalar=100','dn_label_coef=1.0','dn_bbox_coef=1.0']
        t=time.perf_counter();proc=subprocess.run(cmd,cwd=src,env={**os.environ,'PYTHONUNBUFFERED':'1','MPLBACKEND':'Agg','OMP_NUM_THREADS':'2'});elapsed=time.perf_counter()-t
        remaining=recover(pending);done=len(pending)-len(remaining)
        atomic_json(out/'last_hand_batch.json',{'attempted':len(pending),'completed':done,'elapsed_s':elapsed,'returncode':proc.returncode,'backend':extra,'created_utc':utc()})
        if proc.returncode or remaining:raise RuntimeError(f'Hand demo incomplete: {done}/{len(pending)}, exit {proc.returncode}')
if __name__=='__main__':main()
