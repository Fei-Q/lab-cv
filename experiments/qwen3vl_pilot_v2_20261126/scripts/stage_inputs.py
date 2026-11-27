#!/usr/bin/env python3
"""CPU-only: stage approved short clips as immutable 24-frame Qwen inference inputs.

IMPORTANT: The source review ZIP may contain private labels. This script extracts
ONLY explicitly named MP4s and writes a newly constructed label-free manifest.
Never copy the review archive wholesale to the VM.
"""
import argparse,subprocess,zipfile,json,hashlib,shutil,tempfile,tarfile
from pathlib import Path
from pilot_common import read_jsonl,file_sha256,write_json,no_truth_fields

def ffprobe(p):
    cmd=['ffprobe','-v','error','-select_streams','v:0','-show_entries','stream=width,height,avg_frame_rate,nb_frames','-show_entries','format=duration','-of','json',str(p)]
    result=subprocess.run(cmd,capture_output=True,text=True,check=True)
    return json.loads(result.stdout)

def run(args):
    mpath=Path(args.manifest);rows=list(read_jsonl(mpath));ids=[r['case_id'] for r in rows]
    if len(ids)!=len(set(ids)) or not ids:raise ValueError('Nonunique or empty case IDs')
    for row in rows:
        leak=no_truth_fields(row)
        if leak:raise ValueError(f'Label leakage in manifest {row["case_id"]}: {leak}')
        if row['source_split']!='valid' or int(row['expected_frames'])!=24:raise ValueError('This stage requires validation 24-frame cases')
    if args.require_45 and len(rows)!=45:raise ValueError(f'Expected 45 cases; got {len(rows)}')
    out=Path(args.output).resolve()
    if out.exists() and any(out.iterdir()):raise FileExistsError(f'Output is not empty: {out}; use new versioned path')
    out.mkdir(parents=True,exist_ok=True)
    source=Path(args.source).resolve();is_zip=source.is_file()
    if is_zip and not zipfile.is_zipfile(source):raise ValueError('Source file must be a ZIP of approved review clips')
    z=zipfile.ZipFile(source) if is_zip else None
    index=set(z.namelist()) if z is not None else set()
    try:
        emitted=[]
        for row in rows:
            cid=row['case_id'];rel=row['clip_file']
            if not rel.startswith('selected_clips/') or '..' in Path(rel).parts:raise ValueError(f'Unsafe/non-validation clip path: {rel}')
            with tempfile.TemporaryDirectory(prefix='labcv_stage_') as temp:
                if z is not None:
                    if rel not in index:raise FileNotFoundError(f'ZIP missing {rel}')
                    dest=Path(temp)/Path(rel).name
                    with z.open(rel) as inp,dest.open('wb') as o:shutil.copyfileobj(inp,o)
                    movie=dest
                else:
                    movie=source/rel
                if not movie.is_file():raise FileNotFoundError(movie)
                info=ffprobe(movie);stream=info['streams'][0]
                if stream['height']!=448:raise ValueError(f'{cid}: expected 448px input MP4, got {stream["height"]}')
                if abs(float(info['format']['duration'])-3)>0.11:raise ValueError(f'{cid}: expected 3.0s input MP4')
                num,den=map(int,stream['avg_frame_rate'].split('/'))
                if abs(num/den-8)>.03:raise ValueError(f'{cid}: expected 8FPS input MP4')
                frame_root=out/'frames'/cid;frame_root.mkdir(parents=True)
                cmd=['ffmpeg','-nostdin','-hide_banner','-loglevel','error','-threads','1','-filter_threads','1','-i',str(movie),'-vf','fps=8,scale=-2:448','-frames:v','24','-start_number','0','-q:v','3','-y',str(frame_root/'frame_%04d.jpg')]
                p=subprocess.run(cmd,capture_output=True,text=True)
                if p.returncode:raise RuntimeError(f'{cid}: {p.stderr[-800:]}')
                files=sorted(frame_root.glob('frame_*.jpg'))
                if len(files)!=24:raise ValueError(f'{cid}: extracted {len(files)} frames, not 24')
                emitted.append(dict(case_id=cid,source_split='valid',video_id=row['video_id'],participant=row['participant'],protocol=row['protocol'],start_s=row['start_s'],end_s=row['end_s'],fps=8,source_clip_sha256=file_sha256(movie),frames=[dict(file=f'frames/{cid}/{p.name}',sha256=file_sha256(p)) for p in files]))
                print('staged',cid,flush=True)
        (out/'eval_manifest.jsonl').write_text(''.join(json.dumps(x,sort_keys=True)+'\n' for x in emitted))
        write_json(out/'freeze.json',dict(contract_version='labcv_pilot_v2_20261126',source_manifest_sha256=file_sha256(mpath),n_cases=len(emitted),fps=8,frames_per_clip=24,sources='approved_simplified_8fps_video_MP4',note='No labels or demonstrations included'))
        check_package(out,require_45=args.require_45)
        if args.archive:
            arch=Path(args.archive);arch.parent.mkdir(parents=True,exist_ok=True)
            with tarfile.open(arch,'w:gz') as t:
                for item in out.rglob('*'):
                    if item.is_file():t.add(item,arcname=item.relative_to(out).as_posix())
            print('inference-only archive:',arch,'bytes:',arch.stat().st_size)
    finally:
        if z is not None:z.close()

def check_package(root,require_45=False):
    root=Path(root);m=root/'eval_manifest.jsonl'
    rows=list(read_jsonl(m));ids=[x['case_id'] for x in rows]
    if require_45 and len(ids)!=45:raise ValueError('Expected 45 cases')
    if not ids or len(set(ids))!=len(ids):raise ValueError('Empty or duplicate case IDs')
    for r in rows:
        if no_truth_fields(r):raise ValueError('Label leakage')
        if len(r['frames'])!=24 or r['fps']!=8:raise ValueError('Wrong frame count/fps')
        for f in r['frames']:
            path=(root/f['file']).resolve()
            if not path.is_relative_to(root.resolve()):raise ValueError('Path traversal')
            if not path.exists() or file_sha256(path)!=f['sha256']:raise ValueError(f"Corrupt or missing {f['file']}")
    return dict(cases=len(rows),frames=sum(len(x['frames']) for x in rows),participants=len(set(x['participant'] for x in rows)))

if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--source',help='Approved review ZIP OR extracted review folder')
    ap.add_argument('--manifest',help='Selected_45_label_free.jsonl')
    ap.add_argument('--output',required=True)
    ap.add_argument('--archive',help='Optional output .tar.gz to upload to GCP')
    ap.add_argument('--check-only',action='store_true',help='Validate already-staged directory')
    ap.add_argument('--require-45',action='store_true')
    a=ap.parse_args()
    if a.check_only:print(check_package(a.output,require_45=a.require_45))
    else:
        if not a.source or not a.manifest:ap.error('--source and --manifest required without --check-only')
        run(a)