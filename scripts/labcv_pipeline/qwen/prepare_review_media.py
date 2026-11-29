#!/usr/bin/env python3
"""Lossless review samples from the actual decoder, not a processor or review receipt."""
import argparse, hashlib, html, json, re, subprocess
from pathlib import Path
from PIL import Image
from data import Dataset, require
from release_dataset import review_packets, hashes
from build import sha


def write_json(path,obj):
    path.write_text(json.dumps(obj,indent=2,ensure_ascii=False,allow_nan=False)+'\n')


def frame_metadata(info,i):
    if info['kind']=='image':return dict(position=i,source_frame_index=None,source_pts=None,clip_relative_s=None,padding=False)
    j=min(i,info['frame_count']-1)
    return dict(position=i,source_frame_index=info['source_indices'][j],source_pts=info['source_pts'][j],time_base=info['time_base'],clip_relative_s=info['clip_relative_s'][j],padding=i>=info['frame_count'])


def viewer(packet,frames,info,prompt):
    esc=lambda x:html.escape(str(x),quote=True)
    def details(title,obj):return f'<details><summary>{esc(title)}</summary><pre>{esc(json.dumps(obj,indent=2,ensure_ascii=False))}</pre></details>'
    rows=[]
    for f in frames:
        t=f['clip_relative_s'];label=('Annotated image' if t is None else f"{t:.6f}s | source index {f['source_frame_index']} | PTS {f['source_pts']}")+(' | repeated padding' if f['padding'] else '')
        rows.append(f'<figure><img src="{esc(f["file"])}" loading="lazy" alt="{esc(label)}"><figcaption>{esc(label)}</figcaption></figure>')
    return '''<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Lab-CV visual review</title><style>body{font:16px system-ui;max-width:1400px;margin:24px auto;padding:0 20px;color:#18232f;background:#fff}pre{white-space:pre-wrap;overflow-wrap:anywhere;background:#f1f4f6;padding:16px}figure{margin:0 0 12px}img{max-width:100%;height:auto;display:block}figcaption{font-size:13px;margin:6px 0}section{display:grid;grid-template-columns:repeat(auto-fit,minmax(320px,1fr));gap:12px}details{margin:12px 0}button{padding:6px 12px}#single img{max-height:75vh}</style><body>'''+f'<h1>{esc(packet["example_id"])} | Family {esc(packet["family"])}</h1><p>{esc(packet["question"])}</p><p>Inspect every sample before revealing specialist hypotheses or proposed targets. These are exact resized decoder pixels, not a processor audit. Review the original recording separately where available. Mark ambiguous or unobservable evidence unresolved. Padding is not a new observation.</p><p>Source: {esc(packet["visual_ref"]["source_file"])} | SHA256: {esc(info["source_sha256"])}</p><button id="prev">Previous</button> <button id="next">Next</button> <button id="play">Play sampled sequence</button> <span id="count"></span><div id="single"></div><details><summary>All sampled frames</summary><section>'+''.join(rows)+'</section></details>'+details('Reveal model-facing prompt and CV/protocol hypotheses',prompt)+details('Reveal proposed target and source references',{'target':packet['proposed_target'],'source_refs':packet['source_refs']})+details('Frame metadata',info)+f'<p>Review digest: {esc(packet["input_digest"])}</p><p>Use the separate decisions.jsonl template. The viewer makes no judgments. Legacy image identity requires independent verification.</p>'+'''<script>
const frames=[...document.querySelectorAll('section figure')];let i=0,timer=null;const single=document.getElementById('single'),count=document.getElementById('count');function show(){single.replaceChildren(frames[i].cloneNode(true));single.querySelector('img').loading='eager';count.textContent=`${i+1} / ${frames.length}`;}function stop(){clearTimeout(timer);timer=null;document.getElementById('play').textContent='Play sampled sequence';}function advance(){if(i>=frames.length-1){stop();return;}i++;show();timer=setTimeout(advance,350);}document.getElementById('prev').onclick=()=>{stop();i=Math.max(0,i-1);show()};document.getElementById('next').onclick=()=>{stop();i=Math.min(frames.length-1,i+1);show()};document.getElementById('play').onclick=()=>{if(timer){stop();return;}if(i===frames.length-1)i=0;show();document.getElementById('play').textContent='Stop (review playback; not real time)';timer=setTimeout(advance,350)};show();</script></body></html>'''


def prepare(dataset,vocab,video_dir,image_dir,split,out,ids=None,review_required_only=False):
    ds=Dataset(dataset,vocab,video_dir,image_dir,split=split,mode='inspect',ids=ids)
    if review_required_only:ds.ids=[k for k in ds.ids if ds.examples[k]['supervision']['status']=='review_required' or ds.examples[k]['family']=='D']
    require(ds.ids,'no selected examples');require(not out.exists(),'new output directory required');out.mkdir(parents=True)
    packets={p['example_id']:p for p in review_packets(dataset)};report=[];decisions=[]
    for j,k in enumerate(ds.ids):
        require(re.fullmatch(r'[A-Za-z0-9_-]+',k),'unsafe example ID');packet=packets[k];folder=out/k;folder.mkdir();write_json(folder/'review_packet.json',packet)
        try:
            item=ds[j];info=item['media'];pixels=item['pixels'];frames=[]
            record=ds.records[ds.examples[k]['record_id']]
            if info['kind']=='image':
                expected=record['evidence']['spatial'].get('source',{}).get('input_image_sha256')
                require(not expected or expected==info['source_sha256'],'image hash differs from detector source')
                info['detector_image_identity']='hash_matched' if expected else 'independent_confirmation_required'
            if info['kind']=='image':pixels=pixels[None,...]
            for i,arr in enumerate(pixels):
                f=frame_metadata(info,i);name=f'frame_{i:04d}.png';p=folder/name
                Image.fromarray(arr,'RGB').save(p,compress_level=1)
                f.update(file=name,sha256=sha(p),pixel_sha256=hashlib.sha256(arr.tobytes()).hexdigest());frames.append(f)
            media=dict(info,frames=frames,input_digest=packet['input_digest'],review_media_status='decoded_not_reviewed',processor_audit=False)
            write_json(folder/'media_manifest.json',media);write_json(folder/'prompt.json',item['prompt']);(folder/'index.html').write_text(viewer(packet,frames,info,item['prompt']))
            report.append(dict(example_id=k,status='decoded_not_reviewed',n_frames=len(frames),source_sha256=info['source_sha256'],input_digest=packet['input_digest'],media_manifest_sha256=sha(folder/'media_manifest.json')))
        except (ValueError,KeyError,OSError,RuntimeError,subprocess.CalledProcessError) as exc:
            for p in folder.glob('frame_*.png'):p.unlink()
            for name in ('media_manifest.json','prompt.json','index.html'):
                if (folder/name).exists():(folder/name).unlink()
            report.append(dict(example_id=k,status='blocked',reason=str(exc).splitlines()[0][:500],input_digest=packet['input_digest']))
        decisions.append({x:packet[x] for x in ('example_id','input_digest','decision','reviewer','basis','notes','corrected_target','media_identity_confirmed')})
    (out/'decisions.jsonl').write_text(''.join(json.dumps(x,ensure_ascii=False)+'\n' for x in decisions))
    summary=dict(schema_version='labcv.sampled_review.v1',split=split,dataset_hashes=hashes(Path(dataset)),vocab_sha256=sha(Path(vocab)),n_requested=len(report),n_decoded=sum(x['status']=='decoded_not_reviewed' for x in report),n_frames=sum(x.get('n_frames',0) for x in report),n_reviewed=0,results=report,caution='No human review, release or actual processor validation. Playback uses fixed review delay, not real timing. Source image identity must be checked independently. Regenerate after evidence or target changes.')
    write_json(out/'report.json',summary)
    links=''.join(f'<li>{html.escape(x["example_id"])}: '+(f'<a href="{x["example_id"]}/index.html">open samples</a>' if x['status']=='decoded_not_reviewed' else html.escape(x['reason']))+'</li>' for x in report)
    (out/'index.html').write_text('<!doctype html><meta charset="utf-8"><title>Lab-CV review queue</title><h1>Sampled-media review queue</h1><p>No decisions have been made. Use decisions.jsonl after review.</p><ul>'+links+'</ul>')
    return summary

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--dataset',type=Path,required=True);p.add_argument('--vocab',type=Path,required=True);p.add_argument('--video-dir',type=Path,required=True);p.add_argument('--image-dir',type=Path,required=True);p.add_argument('--split',choices=['train','valid'],required=True);p.add_argument('--ids',type=Path);p.add_argument('--review-required-only',action='store_true');p.add_argument('--out',type=Path,required=True);a=p.parse_args();r=prepare(a.dataset,a.vocab,a.video_dir,a.image_dir,a.split,a.out,json.loads(a.ids.read_text()) if a.ids else None,a.review_required_only);print(f"{r['n_decoded']}/{r['n_requested']} decoded; {r['n_frames']} frames; no review decisions")
