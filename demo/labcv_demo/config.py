"""Centralized, optional local configuration; never downloads or starts GPUs."""
import json, os
from pathlib import Path

DEFAULT_EXAMPLE='P4_VALID_0024_01'
DEFAULT_MODE='replay'

def config(root, example=None):
    root=Path(root).resolve();home=Path.home();vm=Path('/mnt/disks/labcv')
    defaults={
        'media_root':str(vm/'media'),
        'trainer':str(home/'LabCV_Correction_Training_Run'),
        'checkpoint':str(vm/'phase4/runs/p4-correction-v1/checkpoints/step-00644'),
        'hf_home':str(vm/'hf_cache'), 'hf_local_only':True,
        'specialist_python':str(home/'labcv-work/env_temporal/bin/python'),
        'specialist_runner':str(root.parent/'src/specialists/native'),
        'finebio_repo':str(home/'labcv-work/FineBio'),
        'finebio_data':str(home/'labcv-data/FineBio_data'),
        'specialist_manifest':str(root/'demo_assets/specialist/input_manifest.json'),
    }
    example=example or os.environ.get('LABCV_EXAMPLE',DEFAULT_EXAMPLE)
    asset_root=Path(os.environ.get('LABCV_DATA_ROOT',str(root.parent/'assets'))).expanduser().resolve()
    selected=os.environ.get('LABCV_CHECKPOINT','auto')
    if selected=='auto':selected='E3' if example=='P4_VALID_0010_02' else 'E5'
    if selected not in ('E3','E5','custom'):raise ValueError('Select auto, E3, E5 or custom')
    if selected=='E3':defaults['checkpoint']=str(vm/'phase4/runs/p4-correction-v1/checkpoints/step-00396')
    elif selected=='custom':defaults['checkpoint']=str(asset_root/'checkpoints/custom')
    defaults['checkpoint_name']=selected
    local={
        'media_root':asset_root/'finebio/media' if (asset_root/'finebio/media').exists() or os.environ.get('LABCV_DATA_ROOT') else asset_root/'finebio/sample/media',
        'trainer':asset_root/'finebio/prepared/LabCV_Correction_Training_Run',
        'checkpoint':asset_root/'checkpoints'/selected,
        'hf_home':asset_root/'checkpoints/hf_cache',
        'specialist_python':asset_root/'env_temporal/bin/python',
        'specialist_runner':root.parent/'src/specialists/native',
        'finebio_repo':asset_root/'finebio/FineBio',
        'finebio_data':asset_root/'finebio/sample/FineBio_data',
    }
    for key, value in local.items():
        if value.exists() or os.environ.get('LABCV_DATA_ROOT'):defaults[key]=str(value)
    path=Path(os.environ.get('LABCV_CONFIG',str(root/'config.local.json'))).expanduser()
    if os.environ.get('LABCV_CONFIG') and not path.is_file():raise FileNotFoundError(f'Explicit configuration does not exist: {path}')
    supplied=json.loads(path.read_text()) if path.is_file() else {}
    unknown=set(supplied)-set(defaults)
    if unknown:raise ValueError(f'Unknown config settings: {sorted(unknown)}')
    defaults.update(supplied)
    if defaults['checkpoint_name'] not in ('E3','E5','custom'):raise ValueError('Invalid checkpoint_name')
    if os.environ.get('LABCV_ADAPTER'):defaults['checkpoint']=os.environ['LABCV_ADAPTER']
    if type(defaults['hf_local_only']) is not bool:raise ValueError('hf_local_only must be a JSON Boolean')
    for key in defaults:
        if key in ('hf_local_only','checkpoint_name'):continue
        p=Path(defaults[key]).expanduser();defaults[key]=p if p.is_absolute() else (root/p).resolve()
    if (defaults['checkpoint']/'adapter_config.json').is_file():
        defaults['checkpoint']=defaults['checkpoint'].parent if defaults['checkpoint'].name=='adapter' else defaults['checkpoint']
    return defaults

def gpu_paths(cfg, recording, mode):
    """Report prerequisites before importing model runtimes or starting inference."""
    from .media import source_path
    import shutil
    adapter=adapter_dir(cfg['checkpoint'])
    needed={
        'Original recording':source_path(cfg['media_root'],recording),
        'Trainer':cfg['trainer']/'modeling.py',
        'Final prompts':cfg['trainer']/'data/valid/prompts.jsonl',
        'Final video plans':cfg['trainer']/'data/valid/video_plans.jsonl',
        'Edit manifests':cfg['trainer']/'data/edit_manifests.jsonl',
        'Recording inventory':cfg['trainer']/'data/recording_inventory.json',
        'Adapter config':adapter/'adapter_config.json',
        'Adapter weights':adapter/'adapter_model.safetensors',
        'ffmpeg':shutil.which('ffmpeg'),'ffprobe':shutil.which('ffprobe'),
    }
    if mode=='specialists_vlm':
        data=cfg['finebio_data']
        needed.update({'Specialist Python':cfg['specialist_python'], 'Specialist runner':cfg['specialist_runner']/'temporal.py', 'Specialist manifest':cfg['specialist_manifest'], 'FineBio source':cfg['finebio_repo']/'step_segmentation/MS-TCN2/model.py', 'MS-TCN++ weights':data/'ckpts/mstcn.model', 'ActionFormer weights':data/'ckpts/actionformer.pth.tar','Step features':data/'features/i3d_features_step_segmentation_fpv'/f'{recording}.npy','Atomic features':data/'features/i3d_features_atomic_operation_detection_fpv'/f'{recording}.npy'})
    return needed

def missing_paths(paths):
    return {k:str(v or 'not found') for k,v in paths.items() if not v or not Path(v).is_file()}


def adapter_dir(path):
    path=Path(path)
    return path/'adapter' if (path/'adapter').is_dir() or not (path/'adapter_config.json').is_file() else path
