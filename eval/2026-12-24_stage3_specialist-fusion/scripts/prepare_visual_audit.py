"""Select reproducible random/diagnostic cases and package exact clips for independent AI review."""
from data import *
import argparse,shutil,zipfile
def select(d,cpu):
    rng=random.Random(d.cfg['seed']);chosen=[]
    def add(c,reason):chosen.append(dict(case=c,reason=reason,video=d.clips[c]['video_id'],start=d.clips[c]['start'],duration=d.clips[c]['duration']))
    for c in rng.sample(d.events,6):add(c,'random_atomic')
    for c in rng.sample(d.seq,2):add(c,'random_sequence')
    with (cpu/'paired.csv').open() as f:rr=list(csv.DictReader(f))
    seen={x['case'] for x in chosen}
    # Diagnostic set deliberately samples different failure patterns. Do not use for prevalence.
    for rel in ('specialist_only','vlm_only','neither'):
        group=sorted({r['case'] for r in rr if r['field']=='verb_manip' and r['head']=='atomic_operation' and r['mode']=='unrestricted' and r['floor']=='0.2' and r['model']=='labcv_e5' and r['relation']==rel}-seen)
        rng.shuffle(group)
        for c in group[:2]:add(c,'diagnostic_'+rel);seen.add(c)
    while sum(x['reason'].startswith('diagnostic_') and x['case'].startswith('E') for x in chosen)<6:
        c=rng.choice(sorted(set(d.events)-seen));add(c,'diagnostic_fill');seen.add(c)
    pool=sorted({r['case'] for r in rr if r['field']=='step' and r['model']=='labcv_e5' and r['relation'] in ('specialist_only','vlm_only','neither')}-seen)
    for c in rng.sample(pool if len(pool)>=2 else sorted(set(d.seq)-seen),2):add(c,'diagnostic_step')
    return chosen
def audit(run,media,out):
    d=Dataset();chosen=select(d,run/'cpu');need(len(chosen)==16,'Audit selection incomplete')
    d.verify_media(media,{x['case'] for x in chosen})
    out.mkdir(parents=True,exist_ok=True);(out/'clips').mkdir(exist_ok=True)
    for x in chosen:
        c=x['case'];p=out/'clips'/(c+'.mp4')
        if p.exists():need(sha(p)==d.receipts[c]['sha256'],'Audit clip changed')
        else:shutil.copy2(media/(c+'.mp4'),p)
    # Blind reviewer sees clip ID and limited instructions; interpretations/results kept separately.
    csvwrite(out/'review_template.csv',[dict(case=x['case'],visible_facts='',ambiguous_or_unobservable='',evidence_times_s='',possible_alternative='',notes='') for x in chosen])
    write(out/'selection_private.json',chosen)
    (out/'README.txt').write_text('Review clips without reading selection_private.json or model predictions first. Times relative to clip. Record visible facts, ambiguity and uncertainty. AI-assisted review is not human ground truth. Selected clips are restricted FineBio data; do not publish.\n')
    dst=out.parent/'stage3_visual_audit_private.zip'
    with zipfile.ZipFile(dst,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=3) as z:
        for f in sorted(out.rglob('*')):
            if f.is_file():z.write(f,f.relative_to(out))
    print('Private audit bundle:',dst)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--run',type=pathlib.Path,default=HERE/'run');p.add_argument('--media',type=pathlib.Path,default=pathlib.Path(read(HERE/'config.json')['stage2_media']));p.add_argument('--out',type=pathlib.Path);a=p.parse_args();audit(a.run,a.media,a.out or a.run/'audit')
