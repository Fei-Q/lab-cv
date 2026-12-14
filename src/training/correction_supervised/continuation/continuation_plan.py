"""Immutable filtered epoch index; never edit original labels or media plans."""
import json,random,collections,hashlib
from pathlib import Path
FIRST=148
PER_EPOCH=124
TOTAL=396
PRESENTATIONS=3157
PEAK=1e-5
WARMUP=13
SCREENS=[50,100,148,272,396]

def build_plan(root):
    root=Path(root); folder=root/'data/train'
    def load(name):
        items=[json.loads(x) for x in (folder/name).read_text().splitlines() if x.strip()]; d={x['example_id']:x for x in items}; assert len(d)==len(items);return d
    targets=load('targets.jsonl'); supervision=load('supervision.jsonl'); order=json.loads((folder/'epoch_order.json').read_text()); assert len(order)==len(set(order))==1177 and set(order)==set(targets)==set(supervision)
    exclude=[]; keep=[]; counts=collections.Counter()
    for i in order:
        t=targets[i]; mask=t['correction_supervision_mask']; corrections=t['target']['corrections']; assert len(mask)==len(corrections) and all(type(x) is bool for x in mask)
        if mask and not any(mask):
            assert supervision[i]['mode']=='steps_direct_loss_only';exclude.append(i);counts['entirely_masked']+=1
        else:
            keep.append(i);counts['no_correction' if not mask else 'all_enabled' if all(mask) else 'mixed']+=1
    assert dict(counts)=={'all_enabled':547,'mixed':186,'no_correction':257,'entirely_masked':187},counts
    assert len(keep)==990
    orders=[]
    for seed in (43,44):
        v=keep.copy();random.Random(seed).shuffle(v);orders.append(v)
    return dict(schema='correction-continuation-plan-v1',counts=dict(counts),excluded_ids=exclude,retained_ids=keep,epoch_orders=orders,seeds=[43,44],first_epoch_updates=FIRST,additional_updates_per_epoch=PER_EPOCH,target_updates=TOTAL,target_presentations=PRESENTATIONS,peak_lr=PEAK,warmup_updates=WARMUP,screen_steps=SCREENS)

def make_groups(first_order,plan):
    groups=[]
    for order in [first_order,*plan['epoch_orders']]:groups.extend(order[i:i+8] for i in range(0,len(order),8))
    assert len(groups)==TOTAL and [len(groups[i-1]) for i in (148,272,396)]==[1,6,6] and sum(map(len,groups))==PRESENTATIONS
    prefix=[0]
    for g in groups:prefix.append(prefix[-1]+len(g))
    return groups,prefix

def reset_schedule(opt,factory):
    # Preserve Adam moments and step counters. Explicitly replace only scheduler/base LR.
    for g in opt.param_groups:g['lr']=PEAK;g['initial_lr']=PEAK
    return factory(opt,WARMUP,2*PER_EPOCH)

if __name__=='__main__':
    import sys
    print(json.dumps(build_plan(sys.argv[1]),indent=2))
