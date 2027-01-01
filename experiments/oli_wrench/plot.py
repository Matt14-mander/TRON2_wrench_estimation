"""Make a data-driven summary from the logged results, no re-fitting."""
from common import ROOT
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt, font_manager, ticker

dest=ROOT/'results'
font=Path('C:/Windows/Fonts/msyh.ttc')
if font.is_file():
    font_manager.fontManager.addfont(font)
    plt.rcParams['font.family']=font_manager.FontProperties(fname=font).get_name()
plt.rcParams.update({'axes.unicode_minus':False,'font.size':11,'text.color':'#172b3a',
                     'xtick.color':'#33495a','ytick.color':'#33495a','axes.labelcolor':'#33495a'})
s=pd.read_csv(dest/'summary.csv')
nom=s.query('model=="nominal"')
ch=pd.read_csv(dest/'challenge.csv')
colors={'A':'#9faeb6','B':'#678395','C':'#3466ac','D':'#7c629d','P':'#c55839','Padapt':'#138976','Gate':'#134d48'}
labels={'A':'A  固定 GMO','B':'B  浮动 GMO','C':'C  独立 KF','D':'D  残差补偿','P':'P  居中融合','Padapt':'静持标定融合','Gate':'标定 + 回退'}

fig=plt.figure(figsize=(14,8.7),facecolor='#f6f8fa')
fig.text(.05,.936,'偏载搬运中，合力误差小也可能掩盖双机承载差的估计偏差',fontsize=22,weight='bold')
fig.text(.051,.891,'OLI 双机四手   /   MuJoCo 原生接触真值   /   力误差按每手三轴分量汇总，越低越好',color='#526475',fontsize=12)
def style(ax,which='y'):
    ax.set_facecolor('#f6f8fa')
    ax.spines[:].set_visible(False)
    ax.grid(axis=which,color='#d9e2e9',lw=.9)
    ax.set_axisbelow(True)
    ax.tick_params(axis='both',length=0,pad=7)
def head(x,y,title,sub):
    fig.text(x,y,title,fontsize=14,weight='bold')
    fig.text(x,y-.035,sub,fontsize=10.7,color='#526475')
head(.05,.815,'01    原定五组与标定扩展','主测 9 条轨迹，单手力 RMSE（N）')
a=fig.add_axes([.156,.48,.285,.25])
style(a,'x')
r=nom.query('load=="all" and case=="all"').set_index('method').force
a.barh(range(6),r,color=[colors[k] for k in r.index],height=.60)
a.set_yticks(range(6),[labels[k] for k in r.index])
a.set_xlim(0,2.27)
a.invert_yaxis()
for i,v in enumerate(r):a.text(v+.04,i,f'{v:.3f}',va='center')
head(.515,.815,'02    偏载时的双机竖向承载差','主测转弯，质心偏移 +16 cm，A 机支撑力减 B 机支撑力（N）')
a=fig.add_axes([.55,.48,.404,.25])
style(a)
with np.load(ROOT/'data/test/gt/turn_1.npz') as z:
    gt=z['w'].reshape(700,10,4,6).mean(1)
with np.load(ROOT/'pred/turn_1_s11_m100.npz') as z:
    d={'gt':gt,'P':z['P'],'Padapt':z['Padapt']}
for k,t in d.items():
    # 50 ms causal moving average is display-only.
    y=-t[:,:,2]@np.array([1,1,-1,-1])
    a.plot(np.arange(1,501)/100,pd.Series(y).rolling(5).mean().values[150:650],
           color=colors.get(k,'#172b3a'),lw=1.65 if k=='gt' else 1.26,
           label=labels.get(k,'接触真值'),linestyle='--' if k=='Padapt' else '-')
a.set_xlim(0,5)
a.set_xlabel('任务时间（s）   ·   仅曲线显示用 50 ms 后向均值',fontsize=10)
a.legend(ncol=3,fontsize=9.5,frameon=False,loc='lower left',bbox_to_anchor=(.0,.965),borderaxespad=0.)
head(.05,.362,'03    新转弯轨迹上的异常回退','±12 cm 偏载，左右转共 4 条轨迹。回退规则仅检查动力学残差，额外接触标签只用于事后分组。')
a=fig.add_axes([.093,.102,.868,.196])
style(a)
for j,k in enumerate(['C','Padapt','Gate']):
    v=ch[ch.method==k].set_index('contacts').force.loc[['all','clean','extra']].values
    x=np.arange(3)+(j-1)*.207
    a.bar(x,v,width=.18,color=colors[k],label=labels[k])
    for u,z in zip(x,v):a.text(u,z+.028,f'{z:.3f}',ha='center',fontsize=10)
a.set_ylim(0,1.60)
a.set_ylabel('单手力 RMSE（N）')
a.set_xticks(np.arange(3),['全部 4,000 窗','无额外接触 3,740 窗','有额外接触 260 窗'])
a.legend(frameon=False,loc='upper left',ncol=3,fontsize=10.4)
fig.text(.05,.023,'每窗 10 ms，重复噪声回放共用物理轨迹。标定需要起步前静持 1 s，融合需要箱体位姿、IMU 和质量假设。',color='#526475',fontsize=10)
fig.savefig(dest/'summary.png',dpi=150)
