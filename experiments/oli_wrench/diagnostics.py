"""Secondary checks. Fixed-gain comparison, post-calibration bias, extra contacts, inertia-matched runs."""
from common import ROOT,SEEDS,TEST,HOLD
from predict import models
from signals import cache,block
from estimators import gmo
from evaluate import rms,METHODS
import pandas as pd,numpy as np
def main():
    params,_=models()
    rows=[]
    for name in TEST+HOLD:
        held=name in HOLD
        with np.load(ROOT/'data/test/gt'/f'{name}.npz') as a:
            gt=block(a['w'])
            other=a['extra'].reshape(-1,10).any(1)
        for seed in ((101,151) if held else SEEDS):
            path=cache('test',name,seed,1.)
            with np.load(path) as a:f=dict(a)
            with np.load(ROOT/'pred'/path.name) as z:pred={k:z[k] for k in METHODS}
            pred['A_same_gain_as_B']=gmo(f,0,*params['B'])
            for k,y in pred.items():
                err=y-gt
                for window,idx in [('task',np.arange(150,650)),('stop',np.arange(650,700)),('entire',np.arange(700))]:
                    x=err[idx]
                    for selection,mask in [('all',np.ones(len(x),bool)),('clean',~other[idx]),('extra',other[idx])]:
                        if not mask.any():continue
                        d=x[mask]
                        rows.append(dict(episode=name,seed=seed,case=name.split('_')[0],method=k,set='held' if held else 'test',
                                         section=window,contacts=selection,n_windows=int(mask.sum()),
                                         force=rms(d[...,:3]),torque=rms(d[...,3:]),
                                         bias_F=rms(d[...,:3].mean(0)),bias_T=rms(d[...,3:].mean(0))))
    df=pd.DataFrame(rows)
    df.to_csv(ROOT/'results/diagnostics.csv',index=False)
    for filt in ['set=="held" and section=="task"','set=="test" and section=="task" and case=="stand" and contacts=="all"',
                 'set=="test" and section=="task" and contacts=="all"']:
        d=df.query(filt)
        print(filt)
        print(d.groupby(['method','contacts'])[['force','torque','bias_F','bias_T']].agg(rms).round(4))
    print(df.query('section=="task" and method=="C" and contacts=="extra"')[['episode','n_windows','force']])
if __name__=='__main__':main()
