"""Create immutable paired jobs; labels never enter model-visible text."""
from util import *
import argparse, random
def choose(native,keys,n,seed):
    rng=random.Random(seed);g=collections.defaultdict(list)
    for c in keys:
        r=native[c]['reference'];g[(r['video_id'].split('_')[0],r['protocol'])].append(c)
    for x in g.values():rng.shuffle(x)
    chosen=[];order=sorted(g);rng.shuffle(order)
    while len(chosen)<n and any(g.values()):
        for k in order:
            if g[k] and len(chosen)<n:chosen.append(g[k].pop())
    return sorted(chosen)
def build(run,singles,oblique,extra):
    clips,native=verify_inputs();media=read(run/'media_manifest.json')
    need(len(set(singles))==len(singles) and 'fpv' in singles,'Singles must include FPV, no duplicates')
    need('overhead' in singles and oblique in singles,'Both dual cameras must have single-view controls')
    need(0<=extra[0]<=60 and 0<=extra[1]<=30,'Invalid full-budget subset counts')
    arms={v:[v] for v in singles};arms['dual_matched']=['overhead',oblique]
    subset=choose(native,[c for c in clips if c.startswith('E')],extra[0],CFG['seed'])+choose(native,[c for c in clips if c.startswith('S')],extra[1],CFG['seed']+1)
    jobs=[];refs={}
    for c in sorted(clips):
        r=native[c]['reference'];refs[c]=r
        combos=dict(arms)
        if c in subset:combos['dual_full']=['overhead',oblique]
        n=round(clips[c]['duration']*CFG['fps'])
        for arm,views in combos.items():
            per=n//2 if arm=='dual_matched' else n;need(per%2==0,'Frame count must be even')
            vv=[]
            for v in views:
                k=f'{c}/{v}';need(k in media,'Missing prepared media '+k)
                vv.append({'view':v,'key':k,'nframes':per})
            jobs.append(dict(id=f'{c}/{arm}',case_id=c,task='atomic' if c.startswith('E') else 'step',arm=arm,videos=vv,prompt='The supplied video or videos show the same time window. If there are multiple views, interpret them jointly as one event, not successive events.\n'+native[c]['prompt'],cap=native[c]['cap'],expected_visual_tokens=sum(x['nframes']//2*(CFG['canvas']//32)**2 for x in vv)))
    plan={'schema':CFG['schema'],'arms':arms,'full_subset':subset,'full_budget_counts':extra,'models':CFG['models'],'jobs':jobs,'references':refs,'media_sha':sha(run/'media_manifest.json'),'source_sha':sha(run/'source_manifest.json'),'config_sha':sha(HERE/'config.json'),'input_sha':sha(HERE/'INPUT_SHA256.json'),'code_sha':{str(p.relative_to(HERE)):sha(p) for p in sorted(HERE.glob('*.py'))}}
    f=run/'plan.json'
    if f.exists():need(read(f)==plan,'Plan already frozen; use new run')
    else:write(f,plan)
    print('Jobs per model by task and arm:',dict(collections.Counter((j['task'],j['arm']) for j in jobs)))
    print(f'{len(jobs)} per model, {len(jobs)*len(CFG["models"])} total full jobs (preflight additional).')
    print('Frozen plan SHA256:',sha(f))
if __name__=='__main__':
    p=argparse.ArgumentParser(__doc__);p.add_argument('--run',type=pathlib.Path,default=pathlib.Path(CFG['run']));p.add_argument('--singles',nargs='+',choices=CFG['views'],default=CFG['views']);p.add_argument('--dual',required=True,choices=['front_left','front_right']);p.add_argument('--full-budget',nargs=2,type=int,metavar=('ATOMIC','STEP'),default=[0,0]);a=p.parse_args();build(a.run,a.singles,a.dual,a.full_budget)
