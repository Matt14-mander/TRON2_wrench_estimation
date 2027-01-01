"""Prospective post-development check. No refitting. Use separate trajectories and seeds."""
from common import HOLD,ROOT
from signals import build,cache,block
from predict import predict,models
from estimators import total,grasp
from collect import record
from evaluate import measure,METHODS
from concurrent.futures import ProcessPoolExecutor
import numpy as np,json,pandas as pd

def job(name):
    record(name)
    for seed in (101,151):
        build(('test',name,seed,1.))
def main():
    with ProcessPoolExecutor(4) as ex:list(ex.map(job,HOLD))
    score()
def score():
    cfg,weights=models()
    records=[]
    for name in HOLD:
        for seed in (101,151):
            path=cache('test',name,seed,1.)
            with np.load(path) as z:f=dict(z)
            pred,estimated=predict(f,cfg,weights)
            np.savez(ROOT/'pred'/path.name,**pred,com_estimated=estimated)
            with np.load(ROOT/'data/test/gt'/f'{name}.npz') as z:
                gt1=z['w'];gt=block(gt1)
                other=z['extra'].reshape(-1,10).any(1)
            info=json.loads((ROOT/'data/test/checks'/f'{name}.json').read_text())
            G=grasp(f)
            for method in METHODS:
                y=pred[method]
                stats,_,_=measure(gt1,gt,y,other,total(G,y),total(G,gt))
                records.append(dict(episode=name,seed=seed,com_y=info['com_y'],estimate=estimated,method=method,**stats))
    df=pd.DataFrame(records)
    df.to_csv(ROOT/'results/holdout.csv',index=False)
    print((df[['method','force','torque','diff_z']].set_index('method').pow(2).groupby(level=0).mean()**.5).to_string())
if __name__=='__main__':main()
