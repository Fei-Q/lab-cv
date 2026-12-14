"""Extend the historical groups without altering any earlier training order."""
import random
from continuation_plan import make_groups,PER_EPOCH
OLD_TOTAL=396
TOTAL=520
PRESENTATIONS=4147
SCREENS=[520]
PEAK4=5e-6
WARMUP4=7
def extend_groups(first_order,plan):
    groups,prefix=make_groups(first_order,plan)
    order=plan['retained_ids'].copy();random.Random(45).shuffle(order)
    assert len(order)==len(set(order))==990 and order not in plan['epoch_orders']
    for i in range(0,len(order),8):
        g=order[i:i+8];groups.append(g);prefix.append(prefix[-1]+len(g))
    assert len(groups)==TOTAL and prefix[396]==3157 and prefix[-1]==PRESENTATIONS and len(groups[-1])==6
    return groups,prefix,order
def renew_epoch4(opt,factory):
    for g in opt.param_groups:g['lr']=PEAK4;g['initial_lr']=PEAK4
    return factory(opt,WARMUP4,PER_EPOCH)
