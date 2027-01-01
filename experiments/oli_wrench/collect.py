"""Physics-only stage. Capture clean sensor sources and separate, privileged contact labels."""
from common import ROOT,TRAIN,TEST,DT,protocol,inertia
import numpy as np
import mujoco as mj
import pair,p4,json,time,argparse
from concurrent.futures import ProcessPoolExecutor

def rotation(q):
    mat=np.empty(9)
    mj.mju_quat2Mat(mat,q)
    return mat.reshape(3,3)

class Log:
    def __init__(self,s,count):
        self.s=s
        self.i=0
        self.m=s.m
        self.d=s.d
        self.q=np.empty((count+1,136))
        self.v=np.empty((count+1,122))
        self.ctrl=np.empty((count,4,7))
        self.R=np.empty((count+1,3,3))
        self.x=np.empty((count+1,3))
        self.gyro=np.empty((count+1,3))
        self.acc=np.empty((count,3))
        self.labels=np.zeros((count,4,6))
        self.extra=np.zeros(count,dtype=int)
        self.object_w=np.zeros((count,6))
        self.force_err=0.
        self.motors=np.r_[17:31,48:62].reshape(4,7)
        self.arm=np.concatenate([a.v for a in s.arms])
        self.buf=np.empty(6)
        assert self.m.nv==128 and self.m.nq==143 and s.b==136 and self.m.opt.timestep==DT
        assert np.all(self.m.actuator_gear[self.motors,0]==1)
        assert np.all(self.m.actuator_trnid[self.motors,0]>=0)
        self.state()
    def state(self):
        d,i=self.d,self.i
        self.q[i]=d.qpos[:136]
        self.v[i]=d.qvel[:122]
        self.x[i]=d.qpos[136:139]
        self.R[i]=rotation(d.qpos[139:143])
        self.gyro[i]=d.qvel[-3:]
        self.vel=d.qvel[-6:-3].copy()
    def before_solve(self):
        self.ctrl[self.i]=self.d.ctrl[self.motors]
    def after_solve(self):
        d,s,i,m=self.d,self.s,self.i,self.m
        self.force_err=max(self.force_err,float(np.max(np.abs(self.ctrl[i]-d.qfrc_actuator[self.arm]))))
        # Unsaturated ideal IMU mounted at geometric centre. Corruption comes later.
        self.acc[i]=self.R[i].T@((d.qvel[-6:-3]-self.vel)/DT-m.opt.gravity)
        for k,c in enumerate(d.contact):
            if c.efc_address<0: continue
            if c.geom1==s.load: g,sign=c.geom2,1.
            elif c.geom2==s.load: g,sign=c.geom1,-1.
            else: continue
            mj.mj_contactForce(m,d,k,self.buf)
            rot=c.frame.reshape(3,3).T
            F=sign*(rot@self.buf[:3])
            T=sign*(rot@self.buf[3:])
            self.object_w[i,:3]-=F
            self.object_w[i,3:]-=T+np.cross(c.pos-self.x[i],F)
            if g not in s.pads:
                self.extra[i]+=1
                continue
            j=s.pads[g]
            self.labels[i,j,:3]+=F
            self.labels[i,j,3:]+=T+np.cross(c.pos-d.geom_xpos[g],F)
        self.i+=1
        self.state()

def make_pair(mass,y):
    # Compile the COM offset in MJCF. Mutating ipos on an already compiled
    # body with the same-frame optimization leaves xipos at the origin.
    from xml.etree import ElementTree as ET
    original=pair.scene
    class Box:
        def tool(self,hand,side):
            ET.SubElement(hand,'geom',name=side+'_pad',type='box',size='.085 .066 .009',
                          pos='0 0 .075',friction='.8 .01 .001',condim='3')
        def build(self,box,mass):
            ET.SubElement(box,'inertial',pos=f'0 {y} 0',mass=str(mass),
                          diaginertia=' '.join(map(str,inertia(mass,y))))
            ET.SubElement(box,'geom',name='load',type='box',size='.13 .8 .07',
                          friction='.8 .01 .001',condim='3')
    def scene(mass):
        return mj.MjModel.from_xml_string(ET.tostring(original(mass,fixture=Box()),encoding='unicode'))
    try:
        pair.scene=scene
        s=pair.Pair(mass)
    finally:
        pair.scene=original
    b=s.m.body('cargo').id
    np.testing.assert_allclose(s.d.xipos[b]-s.d.xpos[b],[0,y,0],atol=1e-10)
    return s

def record(name):
    start=time.perf_counter()
    task,mass,y,speed,rate=protocol(name)
    s=make_pair(mass,y)
    m=s.m
    cargo=m.body('cargo').id
    # 1.5 s prehold, 5 s motion, 0.5 s stop. First free fall supplies a real onset.
    log=Log(s,7000)
    for frame in range(350):
        t=frame/50-1.5
        mode={'stand':'static','slow':'formation','turn':'turn'}[task]
        cmd,h,w=p4.guide(t,s.bases(),mode,duration=5)
        if task!='stand' and 0<=t<5:
            cmd[:,0]+=speed-.45
        if task=='turn':
            # Development uses a different yaw rate. Hold at the last heading after the stop.
            r=np.deg2rad(rate)
            w=r if .5<=t<4.5 else 0.
            h=r*np.clip(t-.5,0,4)
            if 0<=t<5:
                b=s.bases()
                delta=pair.rot(h).T@(b[0,:3]-b[1,:3])-[0,1,0]
                cmd[:,0]=speed-pair.SIDES*(w*.5+np.clip(.7*delta[0],-.12,.12))
                cmd[:,1]=-pair.SIDES*np.clip(.7*delta[1],-.10,.10)
                cmd[:,2]=w+2*(h-np.array([pair.angle(a[3:]) for a in b]))
        f,_,floor=s.step(cmd,h,w,recorder=log)
        if floor or min(s.bases()[:,2])<.65 or s.d.qpos[s.b+2]<.8:
            raise RuntimeError((name,t,'drop or fall'))
        assert np.allclose(f,-log.labels[log.i-20:log.i,:,:3].mean(0),atol=1e-8)
    assert log.i==7000
    group='train' if name in TRAIN else 'test'
    folder=ROOT/'data'/group
    for label in ['kinematics','gt','checks']:(folder/label).mkdir(parents=True,exist_ok=True)
    np.savez_compressed(folder/'kinematics'/name,q=log.q,v=log.v,tau=log.ctrl,rot=log.R,xyz=log.x,gyro=log.gyro,imu=log.acc)
    np.savez_compressed(folder/'gt'/name,w=log.labels,extra=log.extra,object_w=log.object_w)
    idx=slice(2000,6000)
    a,b=-log.labels[idx,:,2].reshape(-1,2,2).sum(-1).mean(0)
    info=dict(name=name,mass=mass,com_y=y,compiled_ipos=m.body_ipos[cargo].tolist(),case=task,speed_input=speed if task!='stand' else 0.,rate=rate if task=='turn' else 0.,
         steps=log.i,extra_steps=int(np.count_nonzero(log.extra)),max_actuator_error=log.force_err,
         box_xy_delta=(log.x[6500,:2]-log.x[1500,:2]).tolist(),yaw_deg=float(np.degrees(np.arctan2(log.R[6500,1,0],log.R[6500,0,0]))),
         support_A_N=a,support_B_N=b,wall_s=time.perf_counter()-start)
    (folder/'checks'/(name+'.json')).write_text(json.dumps(info,indent=2),encoding='utf8')
    print(info,flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--workers',type=int,default=4)
    p.add_argument('--names',nargs='+',default=TRAIN+TEST)
    a=p.parse_args()
    with ProcessPoolExecutor(a.workers) as ex:list(ex.map(record,a.names))
