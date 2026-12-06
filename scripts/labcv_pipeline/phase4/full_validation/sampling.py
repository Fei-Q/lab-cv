"""CPU-only, deterministic pool scheduling. No source metadata is exposed to model."""
import collections, random, math
from execution_data import require
CONDITIONS=('original','prediction_corruption','edited','combined')
DEFAULT_MIX=(.25,.35,.25,.15)
def group(rows):
    g=collections.defaultdict(list)
    for i,r in enumerate(rows):g[r['provenance']['base_id']].append(i)
    return g

def sample_epoch(rows,n,seed,mix=DEFAULT_MIX,seen=None):
    """Unique rows per epoch; one row per base before second passes. Soft quotas.
    Prefer not-yet-presented variants across epochs within the requested condition.
    """
    require(0<n<=len(rows),'examples per epoch must be in [1,pool size]')
    require(len(mix)==4 and all(math.isfinite(x) and x>=0 for x in mix) and abs(sum(mix)-1)<1e-6,'Invalid mixture')
    rng=random.Random(seed);g=group(rows);seen=set() if seen is None else seen
    keys=list(g);rng.shuffle(keys);out=[];counts=collections.Counter()
    for ids in g.values():rng.shuffle(ids)
    while len(out)<n:
        # Process least-used bases first. Within the pass prioritize condition deficit.
        available=[k for k in keys if g[k]];rng.shuffle(available)
        # when budget smaller than base pool, prioritize bases not seen in earlier epochs
        available.sort(key=lambda k:all(i in seen for i in g[k]))
        for k in available:
            if len(out)==n:break
            def priority(i):
                c=rows[i]['provenance']['condition'];return ((len(out)+1)*mix[CONDITIONS.index(c)]-counts[c],i not in seen)
            i=max(g[k],key=priority);g[k].remove(i);out.append(i);counts[rows[i]['provenance']['condition']]+=1
    rng.shuffle(out);return out

def schedule(rows,n,epochs,accumulation,seed,mix=DEFAULT_MIX):
    seen=set();plan=[]
    for ep in range(1,epochs+1):
        ids=sample_epoch(rows,n,seed+ep-1,mix,seen);seen.update(ids)
        plan.extend((ep,ids[j:j+accumulation]) for j in range(0,len(ids),accumulation))
    return plan

def validation_screen(rows,n,seed):
    """Select complete base groups, prioritizing omission/repetition and protocol coverage."""
    g=group(rows);require(0<n<=len(g),'validation base count exceeds available groups');rng=random.Random(seed);keys=list(g);rng.shuffle(keys);chosen=[];counts=collections.Counter()
    def features(k):
        rr=[rows[i] for i in g[k]];x=rr[0]['input'];p=rr[0]['provenance'];return [str(x['protocol'].get('protocol_id',x['protocol'].get('id',x['video_id'].split('_')[1] if '_' in x['video_id'] else x['video_id']))), *sorted({r['provenance']['view'] for r in rr}), 'pair' if any(r['provenance'].get('exact_evidence_pair') for r in rr) else 'no_pair']
    while len(chosen)<n:
        k=max(keys,key=lambda k:sum(1/(1+counts[f]) for f in features(k)));keys.remove(k);chosen.append(k);counts.update(features(k))
    return [rows[i] for k in chosen for i in g[k]]

def describe(rows):
    return dict(records=len(rows),bases=len(group(rows)),recordings=len({r['input']['video_id'] for r in rows}),conditions=dict(collections.Counter(r['provenance']['condition'] for r in rows)),views=dict(collections.Counter(r['provenance']['view'] for r in rows)))
