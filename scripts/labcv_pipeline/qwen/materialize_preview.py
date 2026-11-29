#!/usr/bin/env python3
"""Materialize inspection images from real source media with exact source-index and PTS checks.
Preview JPEGs are not the final native-video training assets; no Qwen processing is performed.
"""
import argparse,json,re,shutil,subprocess,tempfile
from collections import defaultdict
from fractions import Fraction
from pathlib import Path
from build import load,sha,dump
from render_examples import read_jsonl

def run(*args):return subprocess.check_output(list(map(str,args)),text=True)
def probe(path):
    d=json.loads(run('ffprobe','-v','error','-select_streams','v:0','-show_packets','-show_streams','-show_entries','stream=width,height,time_base,avg_frame_rate,nb_frames:packet=pts','-of','json',path));s=d['streams'][0];pts=sorted(int(x['pts']) for x in d['packets']);assert len(pts)==int(s['nb_frames']) and len(set(pts))==len(pts);return s,pts

def materialize(a):
    recs={x['record_id']:x for x in read_jsonl(a.dataset/'evidence_records.jsonl')};ex={x['example_id']:x for x in read_jsonl(a.dataset/'examples.jsonl')};manifest=load(a.dataset/'source_manifest.json');a.out.mkdir(parents=True,exist_ok=False);out=[];groups=defaultdict(list)
    for eid in a.examples:
        r=recs[ex[eid]['record_id']];v=r['visual'];folder=a.out/eid;folder.mkdir()
        if v['kind']=='image':
            src=a.image_dir/v['source_file'];dst=folder/src.name;shutil.copyfile(src,dst);assert sha(src)==sha(dst);out.append({'example_id':eid,'kind':'original_annotated_jpeg','file':str(dst.relative_to(a.out)),'sha256':sha(dst)})
        else:groups[(v['source_file'],v['config']['width'],v['config']['height'])].append((eid,r,folder))
    for (name,w,h),items in groups.items():
        src=a.video_dir/name;vid=Path(name).stem;digest=sha(src);expected=manifest['recordings'][vid].get('local_video_sha256');assert expected and digest==expected;stream,pts=probe(src);base=Fraction(stream['time_base']);indices=sorted({f['source_frame_index'] for _,r,_ in items for f in r['visual']['frames']});assert indices
        for _,r,_ in items:
            for f in r['visual']['frames']:
                assert f['source_pts']==pts[f['source_frame_index']] and Fraction(f['time_base'])==base
                assert abs(f['actual_time_s']-float((f['source_pts']-pts[0])*base))<1e-6
        with tempfile.TemporaryDirectory() as tmp:
            tmp=Path(tmp);expr='+'.join(f'eq(n,{i})' for i in indices);(tmp/'select.txt').write_text(f"select='{expr}',showinfo,scale={w}:{h}:flags=lanczos")
            cmd=['ffmpeg','-nostdin','-hide_banner','-loglevel','info','-copyts','-threads','2','-i',str(src),'-map','0:v:0','-filter_script:v',str(tmp/'select.txt'),'-vsync','0','-an','-frames:v',str(len(indices)),'-q:v','2','-threads','2',str(tmp/'%06d.jpg')];p=subprocess.run(cmd,capture_output=True,text=True,check=True);actual=[int(x) for x in re.findall(r'\bn:\s*\d+\s+pts:\s*(-?\d+)\s+pts_time:',p.stderr)];assert actual==[pts[i] for i in indices],(len(actual),len(indices));files=sorted(tmp.glob('*.jpg'));assert len(files)==len(indices);by_index=dict(zip(indices,files))
            for eid,r,folder in items:
                frames=[]
                for j,f in enumerate(r['visual']['frames']):
                    dst=folder/f'{j:04d}.jpg';shutil.copyfile(by_index[f['source_frame_index']],dst);frames.append({'file':str(dst.relative_to(a.out)),'sha256':sha(dst),'source_frame_index':f['source_frame_index'],'source_pts':f['source_pts'],'time_base':f['time_base'],'actual_time_s':f['actual_time_s'],'clip_relative_s':round(f['actual_time_s']-r['window']['start_s'],6)})
                out.append({'example_id':eid,'kind':'resized_jpeg_inspection_frames','source_sha256':digest,'resolution_wh':[w,h],'frames':frames,'note':'Original PTS verified; Lanczos resize and JPEG compression for inspection, not final processor output.'})
    dump(a.out/'manifest.json',out);print('Verified previews:',[(x['example_id'],len(x.get('frames',[])) or 1) for x in out])
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--dataset',type=Path,required=True);p.add_argument('--video-dir',type=Path,required=True);p.add_argument('--image-dir',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--examples',nargs='+',required=True);materialize(p.parse_args())
