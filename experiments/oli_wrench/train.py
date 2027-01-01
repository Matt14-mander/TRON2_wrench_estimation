"""Train-only hyperparameter selection + learned residual. No test files here."""
from common import ROOT,TRAIN
from signals import cache,block
from estimators import gmo,kf,features
import numpy as np,json,itertools

def objective(y,t):
    # 0.1 m reference lever. Predeclare identical 6D train criterion for A/B/C.
    d=y[20:650]-t[20:650]
    return float(np.mean(d[...,:3]**2)+100*np.mean(d[...,3:]**2))
def load_train():
    pairs=[]
    for i,name in enumerate(TRAIN):
        with np.load(cache('train',name,500+i,1)) as f:
            z=dict(f)
        with np.load(ROOT/'data/train/gt'/f'{name}.npz') as a:
            pairs.append((z,block(a['w'])))
    return pairs
def train():
    pairs=load_train()
    params={}
    trace={}
    for method in ['A','B','C']:
        vals=[]
        if method=='C':
            grid=itertools.product([.4,1.,2.,4.,8.],[.015,.035,.07])
        else:
            grid=itertools.product([.18,.35,.55,.75,.92],[.005,.025,.06])
        for par in grid:
            loss=np.mean([objective(kf(f,*par)[0] if method=='C' else gmo(f,int(method=='B'),*par),gt) for f,gt in pairs])
            vals.append([float(loss),list(par)])
        trace[method]=sorted(vals)
        params[method]=min(vals)[1]
    # Ridge correction chosen by leave-one-development-trajectory-out CV.
    rows=[]
    for f,gt in pairs:
        b=gmo(f,1,*params['B'])
        z=features(b,f)
        rows.append((z.reshape(-1,z.shape[-1]),(gt-b).reshape(-1,6)))
    def fit(rows,lamb):
        x,y=[np.concatenate(col) for col in zip(*rows)]
        mu,sd=x.mean(0),np.maximum(x.std(0),.01)
        z=(x-mu)/sd
        intercept=y.mean(0)
        coef=np.linalg.solve(z.T@z+lamb*len(z)*np.eye(z.shape[1]),z.T@(y-intercept))
        return dict(mean=mu,std=sd,intercept=intercept,coef=coef)
    losses=[]
    for lamb in (.001,.01,.1,1.,10.):
        loss=[]
        for i,(x,y) in enumerate(rows):
            a=fit(rows[:i]+rows[i+1:],lamb)
            pred=(x-a['mean'])/a['std']@a['coef']+a['intercept']
            loss.append(objective(pred.reshape(-1,4,6),y.reshape(-1,4,6)))
        losses.append([float(np.mean(loss)),lamb])
    params['D_ridge']=min(losses)[1]
    trace['D']=losses
    dest=ROOT/'model'
    dest.mkdir(exist_ok=True)
    np.savez(dest/'ridge.npz',**fit(rows,params['D_ridge']))
    (dest/'hyperparameters.json').write_text(json.dumps(params,indent=2))
    (dest/'train_sweep.json').write_text(json.dumps(trace,indent=2))
    print(params)
if __name__=='__main__':train()
