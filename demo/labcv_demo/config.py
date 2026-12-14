"""Centralized, optional local configuration; never downloads or starts GPUs."""
import json, os
from pathlib import Path

DEFAULT_EXAMPLE='P4_VALID_0024_01'
DEFAULT_MODE='replay'

def config(root):
    root=Path(root).resolve();home=Path.home();vm=Path('/mnt/disks/labcv')
    defaults={
        'media_root':str(vm/'media'),
        'trainer':str(home/'LabCV_Correction_Training_Run'),
        'checkpoint':str(vm/'phase4/runs/p4-correction-v1/checkpoints/step-00644'),
        'hf_home':str(vm/'hf_cache'), 'hf_local_only':True,
        'specialist_python':str(home/'labcv-work/env_temporal/bin/python'),
        'specialist_runner':str(root/'third_party/specialist_runner'),
        'finebio_repo':str(home/'labcv-work/FineBio'),
        'finebio_data':str(home/'labcv-data/FineBio_data'),
        'specialist_manifest':str(root/'demo_assets/specialist/input_manifest.json'),
    }
    asset_root=root.parent/'assets'
    local={
        'media_root':asset_root/'finebio/sample/media',
        'trainer':asset_root/'finebio/prepared/LabCV_Correction_Training_Run',
        'checkpoint':asset_root/'checkpoints/E5',
        'hf_home':asset_root/'checkpoints/hf_cache',
        'specialist_python':asset_root/'env_temporal/bin/python',
        'specialist_runner':root.parent/'src/specialists/native',
        'finebio_repo':asset_root/'finebio/FineBio',
        'finebio_data':asset_root/'finebio/sample/FineBio_data',
    }
    for key, value in local.items():
        if value.exists():defaults[key]=str(value)
    path=Path(os.environ.get('LABCV_CONFIG',str(root/'config.local.json'))).expanduser()
    if os.environ.get('LABCV_CONFIG') and not path.is_file():raise FileNotFoundError(f'Explicit configuration does not exist: {path}')
    supplied=json.loads(path.read_text()) if path.is_file() else {}
    unknown=set(supplied)-set(defaults)
    if unknown:raise ValueError(f'Unknown config settings: {sorted(unknown)}')
    defaults.update(supplied)
    if type(defaults['hf_local_only']) is not bool:raise ValueError('hf_local_only must be a JSON Boolean')
    for key in defaults:
        if key=='hf_local_only':continue
        p=Path(defaults[key]).expanduser();defaults[key]=p if p.is_absolute() else (root/p).resolve()
    return defaults

def gpu_paths(cfg, recording, mode):
    """Report prerequisites before importing model runtimes or starting inference."""
    from .media import source_path
    import shutil
    needed={
        'Original recording':source_path(cfg['media_root'],recording),
        'Trainer':cfg['trainer']/'modeling.py',
        'Final prompts':cfg['trainer']/'data/valid/prompts.jsonl',
        'Final video plans':cfg['trainer']/'data/valid/video_plans.jsonl',
        'Edit manifests':cfg['trainer']/'data/edit_manifests.jsonl',
        'Recording inventory':cfg['trainer']/'data/recording_inventory.json',
        'Adapter config':cfg['checkpoint']/'adapter/adapter_config.json',
        'Adapter weights':cfg['checkpoint']/'adapter/adapter_model.safetensors',
        'ffmpeg':shutil.which('ffmpeg'),'ffprobe':shutil.which('ffprobe'),
    }
    if mode=='specialists_vlm':
        data=cfg['finebio_data']
        needed.update({'Specialist Python':cfg['specialist_python'], 'Specialist runner':cfg['specialist_runner']/'temporal.py', 'Specialist manifest':cfg['specialist_manifest'], 'FineBio source':cfg['finebio_repo']/'step_segmentation/MS-TCN2/model.py', 'MS-TCN++ weights':data/'ckpts/mstcn.model', 'ActionFormer weights':data/'ckpts/actionformer.pth.tar','Step features':data/'features/i3d_features_step_segmentation_fpv'/f'{recording}.npy','Atomic features':data/'features/i3d_features_atomic_operation_detection_fpv'/f'{recording}.npy'})
    return needed

def missing_paths(paths):
    return {k:str(v or 'not found') for k,v in paths.items() if not v or not Path(v).is_file()}
