"""Configuration shared across independent capture, model, and evaluation stages."""
import os
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parent
SDK=Path(os.environ.get("OLI_TRANSPORT",r"E:\Robot\oli_multi_robot_sim_v2.6.5\mujoco_sim\transport"))
sys.path.insert(0,str(SDK))
for k in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[k]='1'
DT=.001
N=10
H=N*DT
SEEDS=(11,37,89)
TASKS=('stand','slow','turn')
TEST=[f'{t}_{i}' for t in TASKS for i in range(3)]
TRAIN=[f'dev{i}' for i in range(3)]
HOLD=[f'{t}_{j}' for t in ('slow','turn') for j in (3,4)]
FRESH=[f'turn_{j}' for j in range(5,9)]
def protocol(name):
    if name in TRAIN:
        i=TRAIN.index(name)
        return TASKS[i],[3.3,4.7,3.7][i],[.06,-.08,.10][i],.18,4.0
    t,i=name.split('_')
    if name in FRESH:
        j=FRESH.index(name)
        return t,4.,(.12 if j%2==0 else -.12),.28,(-6. if j<2 else 6.5)
    if name in HOLD:
        return t,4.,(.08 if i=='3' else -.08),.27,6.
    return t,4.,[0.,.16,-.16][int(i)],.22,5.0
def inertia(mass,y):
    import numpy as np
    # Linear density gradient along the long side keeps raw second moments fixed.
    side2=np.array([.26,1.6,.14])**2
    return mass*((side2.sum()-side2)/12-y*y*np.array([1.,0.,1.]))
