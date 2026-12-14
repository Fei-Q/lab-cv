"""Exact source-frame interval extraction for display (not VLM input)."""
from pathlib import Path
import subprocess,json
from fractions import Fraction

def source_path(media_root, recording):
    root=Path(media_root).expanduser(); candidates=[root/f'{recording}.mp4',root/'valid'/f'{recording}.mp4',root/'videos_fpv_valid'/f'{recording}.mp4',root/'videos_fpv'/'videos_fpv_valid'/f'{recording}.mp4']
    return next((p for p in candidates if p.is_file()),None)

def make_preview(source,dest,meta):
    a,b=meta['source_frame_start_inclusive'],meta['source_frame_end_exclusive'];dest=Path(dest);dest.parent.mkdir(parents=True,exist_ok=True)
    info=json.loads(subprocess.check_output(['ffprobe','-v','error','-select_streams','v:0','-show_entries','stream=avg_frame_rate,nb_frames','-of','json',str(source)]))['streams'][0]
    if Fraction(info['avg_frame_rate'])!=Fraction(30000,1001) or int(info['nb_frames'])<b:raise ValueError('Unexpected source timebase/frame count')
    tmp=dest.with_suffix('.tmp.mp4')
    subprocess.run(['ffmpeg','-v','error','-y','-i',str(source),'-an','-vf',f'trim=start_frame={a}:end_frame={b},setpts=PTS-STARTPTS,scale=768:576:flags=bicubic','-c:v','libx264','-crf','20','-pix_fmt','yuv420p','-movflags','+faststart',str(tmp)],check=True)
    n=json.loads(subprocess.check_output(['ffprobe','-v','error','-select_streams','v:0','-show_entries','stream=nb_frames','-of','json',str(tmp)]))['streams'][0]['nb_frames']
    if int(n)!=b-a:raise ValueError('Crop frame count mismatch')
    tmp.replace(dest);return dest
