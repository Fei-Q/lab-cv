"""Alignment audit and fixed-budget video preparation. CPU only."""
from util import *
import argparse,html
from fractions import Fraction
def map_rows(root,run,views,verified):
    clips,_=verify_inputs();ids=sorted({v['video_id'] for v in clips.values()});rows=csvread(run/'mapping.csv')
    pairs={};seen=set()
    for r in rows:
        k=(r['recording'],r['view'])
        need(k not in seen,'Duplicate mapping '+str(k));seen.add(k)
        if k[1] not in views or k[0] not in ids:continue
        need(r['relative_path'],f'Missing mapping {k}')
        p=safe_child(root,r['relative_path']);need(p.is_file() and p.is_relative_to((root/'valid').resolve()),f'Not a validation TPV file: {p}')
        need(r['offset_s']!='' and r['rate']!='',f'Enter proposed offset_s and rate for {k} before audit')
        o,rate=float(r['offset_s']),float(r['rate']);need(math.isfinite(o) and math.isfinite(rate) and rate>0,'Invalid time mapping '+str(k))
        if verified:need(r['sync_verified'].strip().lower()=='yes' and r['sync_note'].strip(),f'Unverified timebase {k}; review alignment and enter evidence')
        pairs[k]=dict(path=str(p),offset=o,rate=rate,note=r['sync_note'],verified=r['sync_verified'],probe=probe(p))
    need(set(pairs)=={(i,v) for i in ids for v in views},'Incomplete selected mapping')
    need(len({v['path'] for v in pairs.values()})==len(pairs),'Same TPV file mapped to multiple recording/camera pairs')
    return pairs
def runff(args):subprocess.run(['ffmpeg','-nostdin','-hide_banner','-loglevel','error','-y',*map(str,args)],check=True)
def audit(root,run,views):
    clips,_=verify_inputs();mapping=map_rows(root,run,views,False);sources={c['video_id']:c['source'] for c in clips.values()}
    out=run/'audit';out.mkdir(parents=True,exist_ok=True)
    assets=read(INPUT/'sources.json')['assets']
    for src in sources.values():
        p=pathlib.Path(src);r=assets[src];need(p.is_file() and p.stat().st_size==r['bytes'] and sha(p)==r['sha256'],'Original FPV source differs '+src)
    lines=['<!doctype html><meta charset="utf-8"><title>Stage 4 sync audit</title><style>body{font:15px sans-serif}table{border-collapse:collapse}td,th{border:1px solid #ccc;padding:4px}img{width:240px}</style><h1>Proposed alignment: check same event and motion across views</h1><p>Rows are early/middle/late FPV time anchors. Inspect source motion using the listed times as needed; stills alone cannot establish frame-precise synchronization.</p>']
    for rec,src in sorted(sources.items()):
        d=probe(src)['duration'];lines.append(f'<h2>{rec}</h2><table><tr><th>FPV time</th>'+''.join(f'<th>{v}</th>' for v in ['fpv',*views])+'</tr>')
        for j,t in enumerate([d*.15,d*.5,d*.85]):
            lines.append(f'<tr><td>{t:.3f}s</td>')
            for v in ['fpv',*views]:
                m=mapping.get((rec,v));p=src if not m else m['path'];s=t if not m else m['offset']+t*m['rate'];f=out/f'{rec}_{j}_{v}.jpg'
                if s<0 or s>=probe(p)['duration']:
                    lines.append('<td>OUT OF RANGE</td>');continue
                runff(['-ss',f'{s:.6f}','-i',p,'-frames:v','1','-vf','scale=320:240:force_original_aspect_ratio=decrease,pad=320:240:(ow-iw)/2:(oh-ih)/2','-threads','1',f])
                need(f.is_file(),'No audit image '+str(f));lines.append(f'<td>{s:.3f}s<br><img src="{html.escape(f.name)}"></td>')
            lines.append('</tr>')
        lines.append('</table>')
    (out/'index.html').write_text('\n'.join(lines));write(out/'mapping_snapshot.json',{'|'.join(k):v for k,v in mapping.items()})
    print('Audit created:',out/'index.html')
def prepare(root,run,fpv,views):
    clips,_=verify_inputs();mp=map_rows(root,run,views,True);receipts=read(INPUT/'media_receipts.json')
    out=run/'media';out.mkdir(parents=True,exist_ok=True);check_space(out)
    # Each TPV source is hashed once, and all frozen FPV clips match Stage 2 exactly.
    sources={k:{**m,**file_receipt(pathlib.Path(m['path']))} for k,m in mp.items()}
    provenance={'config':sha(HERE/'config.json'),'mapping':sha(run/'mapping.csv'),'source':{'|'.join(k):v for k,v in sources.items()},'views':['fpv',*views]}
    p=run/'source_manifest.json'
    if p.exists():need(read(p)==provenance,'Mapping/source changed; use new run')
    else:write(p,provenance)
    rfile=run/'media_manifest.json';done=read(rfile) if rfile.exists() else {}
    for c,x in sorted(clips.items()):
        d=float(x['duration']);n=round(d*CFG['fps']);start=float(x['start']);rec=x['video_id']
        for v in ['fpv',*views]:
            key=f'{c}/{v}';p=out/f'{c}__{v}.mp4';m=mp.get((rec,v))
            if v=='fpv':
                src=fpv/(c+'.mp4');old=receipts[c];need(src.is_file() and src.stat().st_size==old['bytes'] and sha(src)==old['sha256'],'Frozen FPV clip differs '+str(src))
                s=0;rate=1;source_duration=old['duration']
            else:src=pathlib.Path(m['path']);rate=m['rate'];s=m['offset']+start*rate;source_duration=m['probe']['duration']
            need(s>=-1e-6 and s+d*rate<=source_duration+1e-3,f'Window outside source {key}: {s:.3f} to {s+d*rate:.3f} / {source_duration:.3f}')
            s=max(s,0)
            if key in done:
                need(p.is_file() and sha(p)==done[key]['sha256'],'Prepared clip changed '+key);continue
            check_space(out)
            tmp=p.with_suffix('.tmp.mp4');canvas=CFG['canvas'];fps=CFG['fps']
            vf=f'setpts=(PTS-STARTPTS)/{rate:.12g},fps={fps},scale={canvas}:{canvas}:force_original_aspect_ratio=decrease:force_divisible_by=2,pad={canvas}:{canvas}:(ow-iw)/2:(oh-ih)/2,setsar=1'
            runff(['-ss',f'{s:.9f}','-i',src,'-t',f'{d:.9f}','-map','0:v:0','-vf',vf,'-frames:v',n,'-an','-threads','2','-c:v','libx264','-preset','veryfast','-crf','18','-pix_fmt','yuv420p',tmp])
            z=probe(tmp);need(z['width']==z['height']==canvas and int(z['frames'] or 0)==n and Fraction(z['fps'])==fps,f'Wrong prepared frame count/shape {key}: {z}')
            tmp.replace(p);done[key]={**file_receipt(p),**z,'source':str(src),'source_start_s':s,'source_rate':rate,'fpv_start_s':start,'fpv_duration_s':d}
            write(rfile,done);print(f'{len(done)}/{len(clips)*(len(views)+1)} {key}',flush=True)
    need(set(done)=={f'{c}/{v}' for c in clips for v in ['fpv',*views]},'Media coverage mismatch')
    review=run/'case_visibility_review.csv'
    if not review.exists():
        csvwrite(review,[dict(case_id=c,view=v,clip=done[f'{c}/{v}']['path'],alignment_ok='',active_hand_visible='',verb_visible='',manipulated_object_visible='',affected_object_visible='',step_context_visible='',notes='') for c in sorted(clips) for v in ['fpv',*views]])
if __name__=='__main__':
    p=argparse.ArgumentParser(__doc__);p.add_argument('command',choices=['audit','prepare']);p.add_argument('--tpv',type=pathlib.Path,default=pathlib.Path(CFG['tpv']));p.add_argument('--run',type=pathlib.Path,default=pathlib.Path(CFG['run']));p.add_argument('--fpv',type=pathlib.Path,default=pathlib.Path(CFG['fpv_clips']));p.add_argument('--views',nargs='+',choices=CFG['views'][1:],default=CFG['views'][1:]);a=p.parse_args()
    need(len(set(a.views))==len(a.views),'Duplicate views')
    if a.command=='audit':audit(a.tpv,a.run,a.views)
    else:prepare(a.tpv,a.run,a.fpv,a.views)
