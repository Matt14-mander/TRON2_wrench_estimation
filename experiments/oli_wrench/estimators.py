"""Causal 100 Hz wrench estimators. No data loader, contact queries or supervised fitting here."""
from common import H,inertia
import numpy as np

def skew(x):
    a,b,c=np.moveaxis(x,-1,0)
    z=np.zeros_like(a)
    return np.stack([z,-c,b,c,z,-a,-b,a,z],axis=-1).reshape(*x.shape[:-1],3,3)

def gmo(f,idx,alpha,ridge):
    """Exact discrete exponential smoothing of interval momentum innovations, joint torque first."""
    y=(np.diff(f['p'][idx],axis=0)-f['u'][idx])/H
    r=np.zeros_like(y[0])
    out=np.empty_like(y)
    for k,obs in enumerate(y):
        r+=alpha*(obs-r)
        out[k]=r
    G=f['G']
    GT=G.swapaxes(-1,-2)
    return np.linalg.solve(GT@G+ridge**2*np.eye(6),GT@out[...,None])[...,0]

def kf(f,walk,effort):
    """13 states per hand [7 generalized arm momenta, 6 world wrench components].
    The interval's random walk increment acts at its beginning, so it also enters p.
    """
    p,u,G,R=f['p'][1],f['u'][1],f['G'],f['Rp']
    x=np.zeros((4,13,1))
    x[:,:7,0]=p[0]
    P=np.zeros((4,13,13))
    P[:,:7,:7]=R[0]
    P[:,7:,7:]=np.diag([100,100,225,1,1,1])
    Qw=np.diag((walk*np.array([1.,1.,2.,.12,.12,.06]))**2)
    Qp=np.eye(7)*(effort*H)**2
    F=np.tile(np.eye(13),(4,1,1))
    out=np.empty((len(G),4,6))
    cov=np.empty((len(G),4,6,6))
    eye=np.eye(13)
    for k,g in enumerate(G):
        F[:,:7,7:]=H*g
        x=F@x
        x[:,:7,0]+=u[k]
        P[:,7:,7:]+=Qw
        P=F@P@F.transpose(0,2,1)
        P[:,:7,:7]+=Qp
        S=P[:,:7,:7]+R[k+1]
        K=np.linalg.solve(S,P[:,:7,:]).transpose(0,2,1)
        x+=K@(p[k+1,:,:,None]-x[:,:7])
        T=eye-K@eye[:7,:]
        P=T@P@T.transpose(0,2,1)+K@R[k+1]@K.transpose(0,2,1)
        out[k]=x[:,7:,0]
        cov[k]=P[:,7:,7:]
    return out,cov

def features(b,f):
    # Each hand is processed independently. All previous-frame features reset at episode start.
    prev=np.concatenate([np.zeros_like(b[:1]),b[:-1]])
    g=f['G']
    return np.concatenate([b,b-prev,np.tanh(b/np.array([3,3,8,.5,.5,.3])),
                           g[...,:3,:3].reshape(len(g),4,9),f['u'][1]/H],axis=-1)
def residual(b,f,weights):
    z=(features(b,f)-weights['mean'])/weights['std']
    return b+z@weights['coef']+weights['intercept']

def object_measurement(f,m,y):
    """Expected box-on-robots resultant about geometric centre O, in world coordinates.
    Uses geometric-centre accelerometer, attitude, gyro and position. No contact readout.
    """
    R,w=f['rot'],f['gyro']
    r=R[:,:,1]*y
    omega=(R@w[...,None])[...,0]
    vrot=np.cross(omega,r)
    # Geometric-centre specific force plus angular acceleration / centripetal correction to COM.
    F=m*(f['acc']+np.diff(vrot,axis=0)/H)
    ang=(R@(w*inertia(m,y))[...,None])[...,0]
    T=np.diff(ang,axis=0)/H+np.cross(.5*(r[1:]+r[:-1]),F)
    return -np.column_stack([F,T])

def grasp(f):
    # blocks G_i carry each TCP wrench to O, dimensions [time,4,6,6].
    r=f['pos']-f['xyz'][:,None]
    G=np.tile(np.eye(6),(*r.shape[:-1],1,1))
    G[:,:,3:,:3]=skew(r)
    return G
def total(G,w):
    return (G@w[...,None])[...,0].sum(axis=1)

def calibrate(f,c):
    # Only 0.4-1.4 s of initial holding. Not used for the primary (blind) P estimator.
    # Approximate static moment M_O = y * (e_y cross F), one unknown, in metres.
    sub=slice(40,140)
    g=grasp({'pos':f['pos'][sub],'xyz':f['xyz'][sub]})
    net=total(g,c[sub])
    reg=np.cross(f['rot'][sub,:,1],net[:,:3])
    return float(np.clip(np.sum(reg*net[:,3:])/max(np.sum(reg**2),1e-6),-.30,.30))

def fuse(f,c,cov,m=4.,y=0.,adaptive=False):
    """Output-only linear Gaussian update on four independent KF posteriors.
    The fused estimate is not recursively reinjected into the local filters.
    """
    G=grasp(f)
    target=object_measurement(f,m,y)
    if adaptive and len(c)>140:
        calibrated=calibrate(f,c)
        target[140:]=object_measurement(f,m,calibrated)[140:]
    CP=cov@G.swapaxes(-1,-2)
    # Fixed uncertainty floor for noisy object observations and unmodelled wrench.
    V=np.diag(np.square([.30,.30,.35,.23,.09,.23]))
    S=(G@CP).sum(axis=1)+V
    z=np.linalg.solve(S,(target-total(G,c))[...,None])
    return c+(CP@z[:,None])[...,0]
