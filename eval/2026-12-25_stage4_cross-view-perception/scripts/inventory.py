"""Inventory validation TPV; ambiguous mapping remains blank, never guessed."""
from util import *
import argparse,re
VIEWS=CFG['views'][1:]
COLS=['recording','view','relative_path','offset_s','rate','sync_verified','sync_note']
ALIASES={'overhead':r'overhead|top[_ -]?view|(?:^|[/_. -])top(?:[/_. -]|$)','front_left':r'front[_ -]?left|left[_ -]?front','front_right':r'front[_ -]?right|right[_ -]?front'}
def inventory(root,run,aliases):
    clips,_=verify_inputs();ids=sorted({v['video_id'] for v in clips.values()}); root=root.resolve()
    valid=root/'valid';need(valid.is_dir(),f'Extract valid split first: {valid}')
    candidates=[];matched=collections.defaultdict(list)
    for path in sorted(valid.rglob('*')):
        if not path.is_file() or path.suffix.lower() not in ('.mp4','.mov','.mkv','.avi','.m4v'):continue
        rel=path.relative_to(root).as_posix()
        found=[i for i in ids if re.search(r'(?<![A-Za-z0-9])'+re.escape(i)+r'(?![A-Za-z0-9])',rel,re.I)]
        views=[v for v,rx in aliases.items() if re.search(rx,rel,re.I)]
        row={'relative_path':rel,'recording_candidates':'|'.join(found),'view_candidates':'|'.join(views),'bytes':path.stat().st_size}
        candidates.append(row)
        if len(found)==len(views)==1:matched[found[0],views[0]].append(rel)
    need(candidates,'No videos found in validation split')
    csvwrite(run/'inventory.csv',candidates)
    rows=[]
    for rec in ids:
        for v in VIEWS:
            choices=matched[rec,v]
            rows.append(dict(recording=rec,view=v,relative_path=choices[0] if len(choices)==1 else '',offset_s='',rate='',sync_verified='',sync_note=''))
    f=run/'mapping.csv'
    if not f.exists():csvwrite(f,rows,COLS)
    print(f'{len(candidates)} validation videos; {sum(bool(x["relative_path"]) for x in rows)}/{len(rows)} unique automatic matches. Mapping: {f}')
    print('Existing mapping.csv is never overwritten. Verify paths, set offsets/rates, then audit.')
if __name__=='__main__':
    p=argparse.ArgumentParser(__doc__);p.add_argument('--tpv',type=pathlib.Path,default=pathlib.Path(CFG['tpv']));p.add_argument('--run',type=pathlib.Path,default=pathlib.Path(CFG['run']));p.add_argument('--camera-regex',action='append',default=[],help='view=regex for actual path convention')
    a=p.parse_args();aliases=ALIASES.copy()
    for x in a.camera_regex:
        k,rx=x.split('=',1);need(k in VIEWS,'Unknown view '+k);re.compile(rx);aliases[k]=rx
    inventory(a.tpv,a.run,aliases)
