"""Sanity test the structure, aggregate scores and gate decisions. Does not fit any parameter."""
from common import ROOT,TEST,HOLD,FRESH,SEEDS
import numpy as np,pandas as pd,json
def main():
    d=ROOT/'results'
    for name,n in [('per_run',432),('axes',1728),('calibration',54),('holdout',48),('summary',288),('challenge',21)]:
        assert len(pd.read_csv(d/(name+'.csv')))==n,name
    s=pd.read_csv(d/'summary.csv')
    m=s.query('model=="nominal" and load=="all" and case=="all"').set_index('method')
    assert (m.t50_matched==108).all()
    np.testing.assert_allclose(m.t50_confirm_ms,m.t50_ms+10)
    assert len(json.loads((d/'physics_checks.json').read_text())['episodes'])==16
    assert len(json.loads((d/'challenge_checks.json').read_text()))==4
    assert (d/'summary.png').stat().st_size>10000
    ch=pd.read_csv(d/'challenge.csv')
    limit=pd.read_csv(d/'challenge_runs.csv').threshold.unique().item()
    for names,seeds,frame in [(TEST,SEEDS,m),(FRESH,(211,307),ch[ch.contacts=='all'].set_index('method'))]:
        scores={k:[] for k in frame.index}
        for name in names:
            with np.load(ROOT/'data/test/gt'/f'{name}.npz') as z:
                gt=z['w'].reshape(700,10,4,6).mean(1)[150:650]
            for seed in seeds:
                with np.load(ROOT/'pred'/f'{name}_s{seed}_m100.npz') as z:
                    for k in scores:
                        e=z[k][150:650]-gt
                        scores[k].append([np.mean(e[...,:3]**2),np.mean(e[...,3:]**2)])
                    if 'Gate' in z:
                        expected=np.where((z['nis']>limit)[:,None,None],z['C'],z['Padapt'])
                        np.testing.assert_allclose(z['Gate'],expected)
        for k,rows in scores.items():
            np.testing.assert_allclose(np.sqrt(np.mean(rows,axis=0)),frame.loc[k,['force','torque']].astype(float).values)
    print('Passed: published dimensions, physical checks present, T50 convention, direct F/T aggregation and gate decisions.')
if __name__=='__main__':main()
