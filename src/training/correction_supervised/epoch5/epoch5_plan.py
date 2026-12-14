"""Append exactly one epoch to the immutable epoch-4 order."""
import random
from epoch4_plan import extend_groups as extend_epoch4
from continuation_plan import PER_EPOCH
OLD_TOTAL=520
TOTAL=644
PRESENTATIONS=5137
SCREENS=[644]
PEAK5=5e-6
WARMUP5=7
SEED5=46
def extend_groups(first_order,plan):
    groups,prefix,order4=extend_epoch4(first_order,plan)
    order=plan['retained_ids'].copy();random.Random(SEED5).shuffle(order)
    assert len(order)==len(set(order))==990 and order not in [*plan['epoch_orders'],order4]
    for i in range(0,len(order),8):
        g=order[i:i+8];groups.append(g);prefix.append(prefix[-1]+len(g))
    assert len(groups)==TOTAL and prefix[OLD_TOTAL]==4147 and prefix[-1]==PRESENTATIONS and len(groups[-1])==6
    return groups,prefix,order4,order
def renew_epoch5(opt,factory):
    for g in opt.param_groups:g['lr']=PEAK5;g['initial_lr']=PEAK5
    return factory(opt,WARMUP5,PER_EPOCH)
