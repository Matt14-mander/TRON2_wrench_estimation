"""Replay model and measurement synthesis. No contact, simulation accelerations or constraint queries."""
from common import DT,N,H,ROOT,TRAIN,TEST,SEEDS
import numpy as np
from scipy.spatial.transform import Rotation
import mujoco as mj
import pair, time, argparse
from concurrent.futures import ProcessPoolExecutor

def block(x):
    return x.reshape(-1,N,*x.shape[1:]).mean(1)

def sensors(raw,seed):
    # Simulation-derived encoder / IMU / effort proxies. No anti-causal interpolation.
    a={k:raw[k].copy() for k in ('q','v','tau','rot','xyz','gyro','imu')}
    if seed is None:return a
    rng=np.random.default_rng(seed)
    def noise(x,s):return rng.normal(0.,s,x.shape)
    q,v,t=a['q'],a['v'],a['tau']
    q+=noise(q,.00008)
    v+=noise(v,.002)
    for j in (0,68):
        q[:,j:j+3]+=noise(q[:,j:j+3],.001)
        norm=np.linalg.norm(q[:,j+3:j+7],axis=1,keepdims=True)
        q[:,j+3:j+7]/=norm
    for j in (0,61):
        v[:,j:j+3]+=noise(v[:,j:j+3],.002)
    t+=noise(t,.04)+rng.normal(0,.018,t.shape[1:])
    a['xyz']+=noise(a['xyz'],.001)
    a['imu']+=noise(a['imu'],.12)+rng.normal(0,.018,3)
    a['gyro']+=noise(a['gyro'],.001)
    a['rot']=a['rot']@Rotation.from_rotvec(noise(a['xyz'],.0015)).as_matrix()
    return a

class Dynamics:
    def __init__(self,scale):
        # Nominal robot geometry only. The dummy payload is never updated or solved.
        m=self.m=pair.scene(4.)
        self.gids=np.array([m.geom(a+'_'+b+'_pad').id for a in 'AB' for b in ('left','right')])
        self.bodies=m.geom_bodyid[self.gids]
        self.ad=m.jnt_dofadr[m.actuator_trnid[np.r_[17:31,48:62],0]].reshape(4,7)
        self.base=np.r_[0:6,61:67]
        self.d=d=mj.MjData(m)
        if scale!=1.:
            for j in m.dof_bodyid[self.ad.ravel()]:
                m.body_mass[j]*=scale
                m.body_inertia[j]*=scale
            mj.mj_setConst(m,d)
        self.M=np.empty((m.nv,m.nv))
        self.J=np.empty((6,m.nv))
        self.bias=np.empty(m.nv)
    def tick(self,q,v):
        d,m=self.d,self.m
        d.qpos[:136]=q
        d.qvel[:122]=v
        mj.mj_kinematics(m,d)
        mj.mj_comPos(m,d)
        mj.mj_crb(m,d)
        mj.mj_fullM(m,self.M,d.qM)
        mj.mj_comVel(m,d)
        mj.mj_rne(m,d,0,self.bias)
        b=self.bias[self.ad]
        d.qvel[self.base]=0.
        mj.mj_comVel(m,d)
        mj.mj_rne(m,d,0,self.bias)
        bfix=self.bias[self.ad]
        d.qvel[self.base]=v[self.base]
        point=d.xpos[self.bodies]+np.einsum('ijk,ik->ij',d.xmat[self.bodies].reshape(4,3,3),m.geom_pos[self.gids])
        G=np.empty((4,7,6))
        for i,j in enumerate(self.bodies):
            mj.mj_jac(m,d,self.J[:3],self.J[3:],point[i],int(j))
            G[i]=self.J[:,self.ad[i]].T
        return self.M[self.ad,:122],b,bfix,G,point
    def extract(self,a):
        # p_{i+1} = p_i + (M_{i+1}-M_i)v_{i+1} + dt*(tau - b - D v_{i+1} + G w).
        # The implicit damping term matches MuJoCo Euler. Fixed approximation drops six root columns per robot.
        q,v,tau=a['q'],a['v'],a['tau']
        L=len(tau)
        assert L%N==0
        mom=np.zeros((2,L//N+1,4,7))
        u=np.zeros((2,L//N,4,7))
        G=np.zeros((L//N,4,7,6))
        pos=np.zeros((L//N,4,3))
        D=self.m.dof_damping[self.ad]
        old=None
        ms=[]
        cov=[]
        sig=np.full(122,.002)
        sig[np.r_[0:3,61:64]]=np.sqrt(2.)*.002
        start=time.perf_counter()
        for k in range(L+1):
            M,b,bfix,g,fk=self.tick(q[k],v[k])
            p=M@v[k]
            pb=M[:,:,self.base]@v[k,self.base]
            if k:
                j=(k-1)//N
                dM=M-old
                extra=dM@v[k]
                ub=extra-dM[:,:,self.base]@v[k,self.base]
                at=tau[k-1]-D*v[k,self.ad]
                u[0,j]+=ub+DT*(at-prev_fixed)
                u[1,j]+=extra+DT*(at-prev)
            if k%N==0:
                Lm=M*sig
                cov.append(Lm@Lm.transpose(0,2,1)+np.eye(7)*1e-10)
                mom[0,k//N]=p-pb
                mom[1,k//N]=p
                if k:
                    now=time.perf_counter()
                    ms.append((now-start)*1000)
                    start=now
            if k<L:
                G[k//N]+=g/N
                pos[k//N]+=fk/N
            old,prev,prev_fixed=M,b,bfix
        return dict(p=mom,u=u,G=G,pos=pos,Rp=np.array(cov),xyz=block(a['xyz'][:-1]),rot=a['rot'][::N],
                    gyro=a['gyro'][::N],acc=block(np.einsum('tij,tj->ti',a['rot'][:-1],a['imu'])),ms=np.array(ms))
def cache(group,name,seed,scale):
    return ROOT/'cache'/group/f'{name}_s{seed}_m{round(100*scale)}.npz'
def build(job):
    group,name,seed,scale=job
    dest=cache(*job)
    dest.parent.mkdir(exist_ok=True,parents=True)
    with np.load(ROOT/'data'/group/'kinematics'/(name+'.npz')) as raw:
        a=sensors(raw,seed)
    f=Dynamics(scale).extract(a)
    np.savez(dest,**f)
    print(dest.name,round(np.median(f['ms']),3),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--workers',type=int,default=5)
    p.add_argument('--smoke',action='store_true')
    args=p.parse_args()
    jobs=[('train',name,500+i,1.) for i,name in enumerate(TRAIN)]
    jobs+=[('test',name,seed,scale) for name in TEST for seed in SEEDS for scale in (1.,1.1)]
    with ProcessPoolExecutor(args.workers) as ex:list(ex.map(build,jobs[:1] if args.smoke else jobs))
