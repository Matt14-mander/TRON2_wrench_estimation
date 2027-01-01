"""Additional paired kernel timing for the exploratory rule on a fresh-turn recording."""
from common import ROOT
from signals import cache
from predict import models
from gate import gate
from estimators import kf, fuse
from threadpoolctl import threadpool_limits
import numpy as np, time,json
def measure():
    cfg,_=models()
    with np.load(cache('test','turn_5',211,1.)) as a:f=dict(a)
    stats={'C':[],'Padapt':[],'Gate':[]}
    for repeat in range(16):
        for name in np.roll(list(stats),repeat%3):
            start=time.perf_counter_ns()
            c,cov=kf(f,*cfg['C'])
            y=c
            if name!='C':
                y=fuse(f,c,cov,adaptive=True)
                if name=='Gate':y,_=gate(f,c,cov,y)
            elapsed=(time.perf_counter_ns()-start)/1e3/len(y)
            if repeat:stats[name].append(elapsed)
            assert np.isfinite(y).all()
    r=dict(replay='turn_5, s211, nominal, 4 hands, 700-window batch, 15 repeats, 1 BLAS thread, excludes shared model and file IO',
           kernel_us_per_10ms={k:{'median_us':np.median(v),'p95_mean_us':np.percentile(v,95),'replicate_us':v} for k,v in stats.items()})
    (ROOT/'results/timing_gate.json').write_text(json.dumps(r,indent=2))
    print({k:np.median(v) for k,v in stats.items()})
if __name__=='__main__':
    with threadpool_limits(limits=1):measure()
