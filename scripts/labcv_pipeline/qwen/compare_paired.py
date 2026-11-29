#!/usr/bin/env python3
"""Paired cluster bootstrap on matched window-level reference metrics.
Resampling units are participants or recordings, never frames or independent windows.
Does NOT merge predictions across overlapping windows or establish visual correction rates.
"""
import argparse, collections
from pathlib import Path
import numpy as np
from build import load,dump,sha
from data import require,index

def f1(c):
    den=c[1]+c[2];return 2*c[0]/den if den else None

def compare(a,b,unit='participant',samples=2000,seed=42):
    require(a['split']==b['split'] and a['dataset_hashes']==b['dataset_hashes'],'dataset hashes/splits differ')
    x=index(a['rows'],'example_id');y=index(b['rows'],'example_id');require(x.keys()==y.keys(),'example ID sets differ');require(samples>0 and unit in ('participant','recording'),'invalid resampling configuration')
    for k in x:require(all(x[k][f]==y[k][f] for f in ('video_id','family','variant')),'paired example metadata differ')
    scopes={'all':list(x)};scopes.update({f:[k for k in x if x[k]['family']==f] for f in sorted({r['family'] for r in x.values()})});out={}
    for scope,ids in scopes.items():
        keys=sorted(set().union(*(set(x[k]['metrics']) for k in ids))&set().union(*(set(y[k]['metrics']) for k in ids)));stats={}
        for m in keys:
            eligible=[k for k in ids if m in x[k]['metrics'] and m in y[k]['metrics']]
            groups=collections.defaultdict(lambda:np.zeros((2,3),dtype=np.int64))
            for k in eligible:
                v=x[k]['video_id'];g=v.split('_')[0] if unit=='participant' else v
                c=[x[k]['metrics'][m],y[k]['metrics'][m]];require(c[0]['ref']==c[1]['ref'],'reference denominators differ for '+k+':'+m)
                for i,z in enumerate(c):
                    require(0<=z['tp']<=min(z['pred'],z['ref']),'invalid counts');groups[g][i]+=[z['tp'],z['pred'],z['ref']]
            arr=np.stack([groups[g] for g in sorted(groups)]) if groups else np.zeros((0,2,3),np.int64);pooled=arr.sum(axis=0);fa,fb=map(f1,pooled);delta=None if fa is None or fb is None else fb-fa
            # Common clusters sampled jointly, preserving paired conditions and within-group dependence.
            rng=np.random.default_rng(seed);draws=[]
            if len(arr)>=2 and delta is not None:
                for _ in range(samples):
                    z=arr[rng.integers(0,len(arr),len(arr))].sum(axis=0);u,v=map(f1,z)
                    if u is not None and v is not None:draws.append(v-u)
            ci=[float(v) for v in np.quantile(draws,[.025,.975])] if draws else None
            stats[m]={'n_paired_examples':len(eligible),'n_clusters':len(groups),'condition_a_f1':fa,'condition_b_f1':fb,'delta_b_minus_a':delta,'a_counts':pooled[0].tolist(),'b_counts':pooled[1].tolist(),'percentile_95_interval':ci,'valid_bootstrap_draws':len(draws),'small_cluster_warning':len(groups)<10,'not_comparable_examples':len(ids)-len(eligible)}
        out[scope]=stats
    return {'split':a['split'],'dataset_hashes':a['dataset_hashes'],'n_paired_examples':len(x),'cluster_unit':unit,'seed':seed,'n_draws':samples,'scope':{'a':a.get('scope','unspecified'),'b':b.get('scope','unspecified')},'by_scope':out,'caution':'Matched window-level reference agreement only. Shared metrics and eligible examples only. Small-group percentile intervals exploratory; no independent-frame inference, no recording-level deduplication, no visual error correction claim.'}
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--a',type=Path,required=True);p.add_argument('--b',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--unit',choices=['participant','recording'],default='participant');p.add_argument('--samples',type=int,default=2000);p.add_argument('--seed',type=int,default=42);a=p.parse_args();require(not a.out.exists(),'refuse overwrite');r=compare(load(a.a),load(a.b),a.unit,a.samples,a.seed);r['source_reports_sha256']=[sha(a.a),sha(a.b)];dump(a.out,r)
