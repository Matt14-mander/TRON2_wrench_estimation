"""Serial CPU benchmark. Time inference and common preprocessing separately."""
from common import ROOT,SEEDS
import time,json,platform
import numpy as np
from estimators import gmo,kf,residual,fuse
from predict import models
from signals import Dynamics,sensors,cache
from threadpoolctl import threadpool_limits

def bench():
    p,w=models()
    with np.load(ROOT/'data/test/kinematics/turn_1.npz') as raw:
        a=sensors(raw,SEEDS[0])
    dyn=Dynamics(1.)
    ms=[]
    for _ in range(3):
        f=dyn.extract(a)
        ms.extend(f['ms'][10:])
    def caf(adapt):
        c,cov=kf(f,*p['C'])
        return fuse(f,c,cov,adaptive=adapt)
    methods={'A':lambda:gmo(f,0,*p['A']),'B':lambda:gmo(f,1,*p['B']),'C':lambda:kf(f,*p['C'])[0],
             'D':lambda:residual(gmo(f,1,*p['B']),f,w),'P':lambda:caf(False),'Padapt':lambda:caf(True)}
    per={}
    for name,fn in methods.items():
        start=[]
        fn()
        for _ in range(15):
            t=time.perf_counter_ns()
            fn()
            start.append((time.perf_counter_ns()-t)/len(f['G'])/1e3)
        per[name]=dict(median_us=np.median(start),p95_mean_us=np.percentile(start,95),replicate_us=start)
    out=dict(cpu=platform.processor(),system=platform.platform(),BLAS_threads=1,
      replay='turn_1, s11, nominal, all four hands',kernel_us_per_10ms=per,
      shared_model_median_ms=float(np.median(ms)),shared_model_p95_ms=float(np.percentile(ms,95)),
      note='Batch cost per step, 15 x 700 frames after warmup, no file IO. Shared model builds both A and B rows, excludes simulated sensor generation. Not a real-time guarantee.')
    (ROOT/'results/timing.json').write_text(json.dumps(out,indent=2))
    print('Common preproc median/p95 ms',out['shared_model_median_ms'],out['shared_model_p95_ms'])
    print({k:round(v['median_us'],2) for k,v in per.items()})
if __name__=='__main__':
    with threadpool_limits(limits=1):bench()
