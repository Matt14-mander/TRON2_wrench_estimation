"""Prospective check after fixing the innovation gate. Two directions, both signs of 12 cm offset."""
from common import ROOT,FRESH
from collect import record
from signals import build,cache,block,Dynamics
from predict import predict,models
from estimators import kf
from gate import gate,LIMIT
from verify import closure
from concurrent.futures import ProcessPoolExecutor
import numpy as np,pandas as pd,json
def job(name):
    record(name)
    for seed in (211,307):
        build(('test',name,seed,1.))
def score():
    cfg,weights=models()
    dyn=Dynamics(1.)
    checks=[]
    scores=[]
    for name in FRESH:
        checks.append(closure('test',name,dyn))
        for seed in (211,307):
            path=cache('test',name,seed,1.)
            with np.load(path) as a:f=dict(a)
            out,com=predict(f,cfg,weights)
            _,cov=kf(f,*cfg['C'])
            out['Gate'],nis=gate(f,out['C'],cov,out['Padapt'])
            assert np.isfinite(nis).all()
            np.savez(ROOT/'pred'/path.name,**out,com_estimated=com,nis=nis)
            with np.load(ROOT/'data/test/gt'/f'{name}.npz') as a:
                gt=block(a['w'])
                other=a['extra'].reshape(-1,10).any(1)
            for m in ('A','B','C','D','P','Padapt','Gate'):
                e=out[m]-gt
                assert np.isfinite(e).all()
                for tag,mask in [('all',np.ones(700,dtype=bool)),('extra',other),('clean',~other)]:
                    ix=np.flatnonzero(mask[150:650])+150
                    if not len(ix):continue
                    r=e[ix]
                    scores.append(dict(episode=name,seed=seed,method=m,contacts=tag,windows=len(ix),
                         gate_rejects=int((nis[ix]>LIMIT).sum()),threshold=LIMIT,
                         force=np.sqrt(np.mean(r[...,:3]**2)),torque=np.sqrt(np.mean(r[...,3:]**2)),
                         diff_z=np.sqrt(np.mean((r[:,:,2]@np.array([1,1,-1,-1]))**2))))
    for x in checks:
        assert x['object_force_rms_N']<.05 and x['object_torque_rms_Nm']<.05
        assert x['v_quaternion_diff_max']<1e-8 and x['contact_closure_max']<1e-8 and x['ground_truth_virtual_work_max']<1e-8
    (ROOT/'results/challenge_checks.json').write_text(json.dumps(checks,indent=2))
    df=pd.DataFrame(scores)
    df.to_csv(ROOT/'results/challenge_runs.csv',index=False)
    rows=[]
    for (m,label),d in df.groupby(['method','contacts']):
        rows.append(dict(method=m,contacts=label,windows=d.windows.sum(),gate_rejects=d.gate_rejects.sum(),
                     **{col:np.sqrt(np.average(d[col]**2,weights=d.windows)) for col in ['force','torque','diff_z']}))
    s=pd.DataFrame(rows)
    s.to_csv(ROOT/'results/challenge.csv',index=False)
    print(s.round(4).to_string(index=False))
if __name__=='__main__':
    with ProcessPoolExecutor(4) as ex:list(ex.map(job,FRESH))
    score()
