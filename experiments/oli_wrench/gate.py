"""Post-hoc diagnostic. Fixed threshold chosen before running the gate. No label inputs to gate()."""
from common import ROOT, TEST, HOLD, SEEDS
from signals import cache,block
from estimators import kf,calibrate,grasp,object_measurement,total
from predict import models
from scipy.stats import chi2
import numpy as np
import pandas as pd

# Same nominal fusion uncertainty as fuse(). Nominal reference only, not a calibrated probability.
LIMIT=chi2.ppf(.999,df=6)
def gate(f,c,cov,padapt):
    G=grasp(f)
    target=object_measurement(f,4.,0.)
    if len(c)>140:
        target[140:]=object_measurement(f,4.,calibrate(f,c))[140:]
    e=target-total(G,c)
    V=np.diag(np.square([.30,.30,.35,.23,.09,.23]))
    S=(G@cov@G.swapaxes(-1,-2)).sum(axis=1)+V
    nis=(e*np.linalg.solve(S,e[...,None])[...,0]).sum(axis=1)
    return np.where((nis>LIMIT)[:,None,None],c,padapt),nis

def main():
    models_cfg,_=models()
    runs=[]
    for name in TEST+HOLD:
        held=name in HOLD
        for seed in ((101,151) if held else SEEDS):
            path=cache('test',name,seed,1.)
            with np.load(path) as a:f=dict(a)
            c,cov=kf(f,*models_cfg['C'])
            with np.load(ROOT/'pred'/path.name) as a:
                np.testing.assert_allclose(c,a['C'])
                cal=a['Padapt']
                p=a['P']
            y,nis=gate(f,c,cov,cal)
            # Labels opened only after all predictions are frozen.
            with np.load(ROOT/'data/test/gt'/f'{name}.npz') as a:
                gt=block(a['w'])
                other=a['extra'].reshape(-1,10).any(1)
            for method,out in dict(C=c,P=p,Padapt=cal,Gate=y).items():
                e=out[150:650]-gt[150:650]
                runs.append(pd.DataFrame(dict(split='held' if held else 'main',episode=name,seed=seed,method=method,
                    extra=other[150:650],rejected=nis[150:650]>LIMIT,
                    force=np.mean(e[...,:3]**2,(1,2)),torque=np.mean(e[...,3:]**2,(1,2)),
                    diff_z=(e[:,:,2]@np.array([1,1,-1,-1]))**2)))
    d=pd.concat(runs)
    stats=[]
    for (split,m),g in d.groupby(['split','method']):
        for label,sub in [('all',g),('clean',g[~g.extra]),('extra',g[g.extra])]:
            if sub.empty:continue
            stats.append(dict(split=split,method=m,contacts=label,windows=len(sub),threshold=LIMIT,
                        gate_rejects=int(sub.rejected.sum()),**np.sqrt(sub[['force','torque','diff_z']].mean()).to_dict()))
    df=pd.DataFrame(stats)
    df.to_csv(ROOT/'results/gate.csv',index=False)
    print(df.round(4).to_string(index=False))
if __name__=='__main__':main()
