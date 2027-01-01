"""No GT access. Consume instrument signals & development weights. Blind to the actual COM."""
from common import ROOT,TEST,SEEDS
from estimators import gmo,kf,residual,fuse,calibrate
from signals import cache
import numpy as np,json,time
def models():
    with np.load(ROOT/'model/ridge.npz') as a:
        weights=dict(a)
    params=json.loads((ROOT/'model/hyperparameters.json').read_text())
    return params,weights
def predict(f,params,weights):
    # No case, trajectory or seed identifiers are available to any filter.
    robot={key:f[key] for key in ('p','G','u','Rp')}
    a=gmo(robot,0,*params['A'])
    b=gmo(robot,1,*params['B'])
    c,cov=kf(robot,*params['C'])
    d=residual(b,robot,weights)
    predictions={'A':a,'B':b,'C':c,'D':d}
    for mass,tag in ((4.,''),(4.4,'_m110')):
        predictions['P'+tag]=fuse(f,c,cov,mass)
        predictions['Padapt'+tag]=fuse(f,c,cov,mass,adaptive=True)
    return predictions,calibrate(f,c) if len(c)>=140 else 0.
def main():
    dest=ROOT/'pred'
    dest.mkdir(exist_ok=True)
    params,weights=models()
    start=time.perf_counter()
    for name in TEST:
        for seed in SEEDS:
            for scale in (1.,1.1):
                path=cache('test',name,seed,scale)
                with np.load(path) as a:f=dict(a)
                preds,center=predict(f,params,weights)
                assert all(v.shape==(700,4,6) and np.isfinite(v).all() for v in preds.values())
                np.savez(dest/path.name,**preds,com_estimated=center)
    print('54 replays, 8 predictions each. Time (s)',round(time.perf_counter()-start,2))
if __name__=='__main__':main()
