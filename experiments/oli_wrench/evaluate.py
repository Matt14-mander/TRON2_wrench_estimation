"""Offline evaluation. Labels are also available to verification and post-prediction diagnostics."""
from common import ROOT,TEST,SEEDS,N,DT,H
from signals import cache,block
from estimators import grasp,total
import numpy as np, json, csv
import pandas as pd
DEST=ROOT/'results'
AXES='Fx Fy Fz Tx Ty Tz'.split()
METHODS=['A','B','C','D','P','Padapt']
def rms(x):
    return float(np.sqrt(np.mean(np.square(x))))
def firsthit(x,threshold,n):
    above=x>=threshold
    mask=np.convolve(above.astype(int),np.ones(n,dtype=int),'valid')==n
    indices=np.flatnonzero(mask)
    return int(indices[0]) if len(indices) else None
def delay(gt1,gt,y):
    lag=[];xc=[];onset=[]
    for i in range(4):
        threshold=-gt[50:140,i,2].mean()*.5
        a=firsthit(-gt1[:200,i,2],threshold,10)
        b=firsthit(-y[:20,i,2],threshold,2)
        c=firsthit(-gt[:20,i,2],threshold,2)
        if a is not None and b is not None:
            lag.append((b+1)*10-(a+1))
        if b is not None and c is not None:onset.append((b-c)*10)
        # Dynamic delay only if Fz has at least 0.5 N std; use the same support for every lag.
        base=gt[160:640,i,2]
        if np.std(base)>=.5:
            offsets=np.arange(-5,9)
            scores=[np.corrcoef(base,y[160+k:640+k,i,2])[0,1] for k in offsets]
            xc.append(int(offsets[np.argmax(scores)])*10)
    return dict(t50_mean_ms=np.mean(lag) if lag else np.nan,t50_hand_count=len(lag),
        t50_confirm_ms=np.mean(lag)+10 if lag else np.nan,
        t50_vs_window_ms=np.mean(onset) if onset else np.nan,
        dyn_lag_ms=np.median(xc) if xc else np.nan,dyn_hands=len(xc))
def measure(gt1,gt,y,others,net,net_gt):
    active=slice(150,650)
    e=y-gt
    task=e[active]
    clean=task[~others[active]]
    bias=e[50:140].mean(0)
    net_error=(net-net_gt)[active]
    share=task[:,:,2].reshape(len(task),2,2).sum(2)
    metrics=dict(force=rms(task[...,:3]),torque=rms(task[...,3:]),force_clean=rms(clean[...,:3]),torque_clean=rms(clean[...,3:]),
        steady_force=rms(bias[:,:3]),steady_torque=rms(bias[:,3:]),
        net_force=rms(net_error[:,:3]),net_torque=rms(net_error[:,3:]),
        diff_z=rms(share[:,0]-share[:,1]),nonpad_windows=int(others[active].sum()),
        **delay(gt1,gt,y))
    return metrics,task,bias
def main():
    DEST.mkdir(exist_ok=True)
    episodes=[];axes=[];allcom=[]
    # Three corrupted sensor replays each. Same truth, same noise for every method and parameter perturbation.
    for name in TEST:
        t,ix=name.split('_')
        with np.load(ROOT/'data/test/gt'/f'{name}.npz') as gtfile:
            gt1=gtfile['w']
            gt=block(gt1)
            other=gtfile['extra'].reshape(-1,N).any(1)
        info=json.loads((ROOT/'data/test/checks'/f'{name}.json').read_text())
        for seed in SEEDS:
            for scale in (1.,1.1):
                path=cache('test',name,seed,scale)
                with np.load(path) as z:G=grasp({'pos':z['pos'],'xyz':z['xyz']})
                # All methods use the same observed lever arms for this secondary aggregate metric.
                netgt=total(G,gt)
                with np.load(ROOT/'pred'/path.name) as z:pred=dict(z)
                key=dict(episode=name,case=t,load='center' if ix=='0' else 'eccentric',com_y=info['com_y'],seed=seed,arm_scale=scale)
                allcom.append(dict(**key,com_est=float(pred['com_estimated']),error_mm=1000*(float(pred['com_estimated'])-info['com_y'])))
                for method in METHODS:
                    for mass in ([4.,4.4] if method.startswith('P') else [4.]):
                        y=pred[method+('_m110' if mass==4.4 else '')]
                        base=dict(**key,method=method,mass_used=mass if method.startswith('P') else None)
                        scores,err,bias=measure(gt1,gt,y,other, total(G,y),netgt)
                        episodes.append(dict(**base,**scores))
                        for h,hand in enumerate(('AL','AR','BL','BR')):
                            row=dict(**base,hand=hand)
                            for j,ax in enumerate(AXES):
                                row[ax+'_rmse']=rms(err[:,h,j])
                                row[ax+'_steady_bias']=bias[h,j]
                                row[ax+'_task_bias']=err[:,h,j].mean()
                            axes.append(row)
    df=pd.DataFrame(episodes)
    df.to_csv(DEST/'per_run.csv',index=False)
    pd.DataFrame(axes).to_csv(DEST/'axes.csv',index=False)
    com=pd.DataFrame(allcom)
    com.to_csv(DEST/'calibration.csv',index=False)
    print('COM MAE mm',com.groupby(['arm_scale','load']).error_mm.apply(lambda z:z.abs().mean()).to_dict())
    summary=[]
    for arm,mass,mode in [(1,4,'nominal'),(1.1,4,'arm+10'),(1,4.4,'mass+10'),(1.1,4.4,'both+10')]:
        data=df[(df.arm_scale==arm)&((df.mass_used==mass)|df.mass_used.isna())]
        for load in ('center','eccentric','all'):
            sub=data if load=='all' else data[data.load==load]
            for case in ('stand','slow','turn','all'):
                sel=sub if case=='all' else sub[sub['case']==case]
                for method in METHODS:
                    rows=sel[sel.method==method]
                    row=dict(model=mode,load=load,case=case,method=method,runs=len(rows),motions=rows.episode.nunique())
                    for k in ('force','torque','steady_force','steady_torque','diff_z','net_force','net_torque','force_clean','torque_clean'):
                        # Equal weight per rollout. Each main rollout supplies exactly 500 windows.
                        row[k]=rms(rows[k])
                        row[k+'_mean']=rows[k].mean()
                        row[k+'_sd']=rows[k].std()
                    row['t50_ms']=rows.t50_mean_ms.mean()
                    row['t50_confirm_ms']=rows.t50_confirm_ms.mean()
                    row['t50_matched']=int(rows.t50_hand_count.sum())
                    row['t50_window_ms']=rows.t50_vs_window_ms.mean()
                    row['dyn_lag_ms']=rows.dyn_lag_ms.dropna().median() if rows.dyn_lag_ms.notna().any() else None
                    summary.append(row)
    s=pd.DataFrame(summary)
    s.to_csv(DEST/'summary.csv',index=False)
    for scale in ['nominal','both+10']:
        print(s[(s.model==scale)&(s['case']=='all')&(s.load!='all')][['model','load','method','force','torque','steady_force','diff_z','net_force','t50_ms','dyn_lag_ms']].round(4).to_string(index=False))
    print('turn_2 nonpad windows',df[(df.episode=='turn_2')].nonpad_windows.unique())
if __name__=='__main__':main()
