"""Optional: reconstruct missing clips only from original verified local MP4s.
Exact archived clip bytes required; reject alternate encodes."""
from data import *
import argparse,subprocess
def restore(media,source_dir):
    panel=INPUT/'panel';clips=read(panel/'clips.json');receipts=read(panel/'media_receipts.json');assets=read(panel/'sources.json')['assets'];media.mkdir(parents=True,exist_ok=True)
    checked=set()
    for c,x in sorted(clips.items()):
        p=media/(c+'.mp4');r=receipts[c]
        if p.exists():need(p.stat().st_size==r['bytes'] and sha(p)==r['sha256'],'Existing media changed '+str(p));continue
        src=source_dir/pathlib.Path(x['source']).name if source_dir else pathlib.Path(x['source'])
        if src not in checked:
            a=assets[x['source']];need(src.is_file() and src.stat().st_size==a['bytes'] and sha(src)==a['sha256'],'Original source missing or changed '+str(src));checked.add(src)
        t=p.with_suffix('.tmp.mp4')
        subprocess.run(['ffmpeg','-nostdin','-v','error','-y','-ss',str(x['start']),'-i',str(src),'-t',str(x['duration']),'-map','0:v:0','-vf','pad=ceil(iw/2)*2:ceil(ih/2)*2','-an','-threads','2','-c:v','libx264','-preset','veryfast','-crf','18','-pix_fmt','yuv420p','-movflags','+faststart',str(t)],check=True)
        if t.stat().st_size!=r['bytes'] or sha(t)!=r['sha256']:
            t.unlink();raise ValueError('Encoded clip differs from frozen receipt. Reuse original Stage2 media; do not bypass hashes.')
        t.replace(p);print('Restored',c,flush=True)
    print('All clip identities verified')
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--media',type=pathlib.Path,default=pathlib.Path(read(HERE/'config.json')['stage2_media']));p.add_argument('--source-dir',type=pathlib.Path);a=p.parse_args();restore(a.media,a.source_dir)
