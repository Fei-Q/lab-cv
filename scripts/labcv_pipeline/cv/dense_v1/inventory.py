"""Verify exact remote file identities without retrieving labels or video content."""
import argparse,subprocess,json
from pathlib import Path
ROOT=Path(__file__).resolve().parent
plan=json.loads((ROOT/'dense_manifest.json').read_text());im=json.loads((ROOT/'test_sparse/image_metadata.json').read_text())['images']
def ls(path,*options):
    return set(subprocess.check_output(['rclone','lsf',path,'--files-only',*options],text=True).splitlines())
def main():
    p=argparse.ArgumentParser();p.add_argument('remote');a=p.parse_args();remote=a.remote.rstrip('/');base=remote.split(':',1)[0]+':'
    for split,rs in plan['splits'].items():
        wanted={r['video_id']+'.mp4' for r in rs};actual=ls(base,'--drive-root-folder-id',plan['remote_folder_ids'][split]);missing=wanted-actual
        if missing:raise RuntimeError(f'{split}: missing source videos: {sorted(missing)}')
        print('OK video inventory',split,len(wanted))
    for path,names in [('features/i3d_features_step_segmentation_fpv',{r['video_id']+'.npy' for r in plan['splits']['test']}),('features/i3d_features_atomic_operation_detection_fpv',{r['video_id']+'.npy' for r in plan['splits']['test']}),('object_detection_images',{x['file_name'] for x in im})]:
        missing=names-ls(remote+'/'+path)
        if missing:raise RuntimeError(f'Missing test assets from {path}: {sorted(missing)}')
        print('OK test inventory',path,len(names))
if __name__=='__main__':main()
