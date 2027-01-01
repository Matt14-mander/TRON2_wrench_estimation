"""Physics closure and causality tests. This verifier is offline, never used in prediction."""
from common import ROOT,TEST,TRAIN,HOLD,N,H,DT,SEEDS
from signals import Dynamics,block,sensors,cache
from estimators import grasp,total,object_measurement,kf
from predict import predict,models
import numpy as np, mujoco as mj, json, platform

def closure(group,name,dyn):
    dest=ROOT/'data'/group
    info=json.loads((dest/'checks'/f'{name}.json').read_text())
    assert abs(info['compiled_ipos'][1]-info['com_y'])<1e-10
    assert info['max_actuator_error']<1e-8
    with np.load(dest/'kinematics'/f'{name}.npz') as a: x=sensors(a,None)
    with np.load(dest/'gt'/f'{name}.npz') as a:
        gt=a['w']; obj=a['object_w']; extra=a['extra']>0
    # Whole-interval force/torque balance from IMU reconstructed independently of contact forces.
    f=dict(rot=x['rot'][::N],gyro=x['gyro'][::N],acc=block(np.einsum('tij,tj->ti',x['rot'][:-1],x['imu'])))
    err=object_measurement(f,info['mass'],info['com_y'])+block(obj)
    # Independent 1 kHz arm equations on a systematic subsample. Check each application point.
    resid=[]; virtual=[]; sv=[]; neterr=[]; checkv=[]
    for i in range(0,len(gt),31):
        M,b,bfix,G,pt=dyn.tick(x['q'][i],x['v'][i])
        m,d=dyn.m,dyn.d
        v0,v1=x['v'][i:i+2]
        observed=M@((v1-v0)/DT)+b+m.dof_damping[dyn.ad]*v1[dyn.ad]-x['tau'][i]
        resid.append(observed-(G@gt[i,:,:,None])[...,0])
        sv.append(np.linalg.svd(G,compute_uv=False)[:,-1])
        if not extra[i]:
            neterr.append(total(grasp(dict(pos=pt[None],xyz=x['xyz'][i:i+1])),gt[i:i+1])[0]+obj[i])
        q0=m.qpos0.copy();q0[:136]=x['q'][i]
        q1=q0.copy();q1[:136]=x['q'][i+1]
        dv=np.zeros(m.nv)
        mj.mj_differentiatePos(m,dv,DT,q0,q1)
        checkv.append(np.max(np.abs(dv[:122]-v1)))
        for j in range(4):
            target=np.zeros(m.nv)
            mj.mj_applyFT(m,d,gt[i,j,:3],gt[i,j,3:],pt[j],int(dyn.bodies[j]),target)
            virtual.append(np.max(abs(target[dyn.ad[j]]-G[j]@gt[i,j])))
    return dict(run=name,ground_truth_virtual_work_max=float(max(virtual)),contact_closure_max=float(np.max(np.abs(neterr))),
       v_quaternion_diff_max=float(max(checkv)),min_sigma=float(np.min(sv)),extra_steps=int(extra.sum()),
       arm_joint_residual_rms_Nm=float(np.sqrt(np.mean(np.square(resid)))),
       arm_joint_residual_peak_Nm=float(np.max(np.abs(resid))),
       object_force_rms_N=float(np.sqrt(np.mean(err[:,:3]**2))),
       object_torque_rms_Nm=float(np.sqrt(np.mean(err[:,3:]**2))))

def checks():
    dyn=Dynamics(1.)
    audit=[closure(group,name,dyn) for group,names in [('train',TRAIN),('test',TEST+HOLD)] for name in names]
    m=dyn.m
    eigen=np.linalg.eigvalsh(dyn.M)
    assert m.nq==143 and m.nv==128 and eigen.min()>0
    # verify qvel of root via point velocity Jacobian on a nontrivial rotation.
    d=dyn.d
    root=m.body('A_base_link').id
    J=np.zeros((6,m.nv))
    mj.mj_jacBody(m,d,J[:3],J[3:],root)
    np.testing.assert_allclose(J[:3,:3],np.eye(3),atol=1e-9)
    np.testing.assert_allclose(J[3:,3:6],d.xmat[root].reshape(3,3),atol=1e-9)
    # Prefix agreement before, during and after static calibration. Corrupting object sensors cannot change local estimates.
    params,weights=models()
    with np.load(cache('test','turn_2',11,1.)) as a:f=dict(a)
    full,_=predict(f,params,weights)
    causal={}
    for k in [65,140,141,299,521]:
        prefix={key:(v[:,:k+1] if key=='p' else v[:,:k] if key=='u' else v[:k+1] if key in ('Rp','rot','gyro') else v[:k]) for key,v in f.items()}
        hat,_=predict(prefix,params,weights)
        causal[k]=max(float(np.max(abs(hat[key]-full[key][:k]))) for key in full)
    changed={**f,'acc':np.zeros_like(f['acc']),'xyz':f['xyz']+.02}
    perturbed,_=predict(changed,params,weights)
    for key in 'ABCD':np.testing.assert_array_equal(full[key],perturbed[key])
    assert np.max(abs(full['P']-perturbed['P']))>.1
    c,cov=kf(f,*params['C'])
    assert np.linalg.eigvalsh(cov).min()>0
    assert max(causal.values())<1e-8
    result=dict(mujoco=mj.__version__,python=platform.python_version(),numpy=np.__version__,nq=m.nq,nv=m.nv,nu=m.nu,
      free_linear_world_and_angular_body_checked=True,arm_joint_vel_indices=dyn.ad.tolist(),min_eigenvalue_M_one_frame=eigen.min(),
      max_asymmetry_M=np.max(abs(dyn.M-dyn.M.T)),local_methods_invariant_to_object_sensor_perturbation=True,
      max_abs_prefix_diff=causal,episodes=audit)
    (ROOT/'results').mkdir(exist_ok=True)
    print('max across',len(audit),'trajectories', {k:max(row[k] for row in audit) for k in audit[0] if k!='run'},'causal',causal)
    for r in audit:
        assert r['v_quaternion_diff_max']<1e-8 and r['contact_closure_max']<1e-8 and r['ground_truth_virtual_work_max']<1e-8
        assert r['object_force_rms_N']<.05 and r['object_torque_rms_Nm']<.05
    (ROOT/'results'/'physics_checks.json').write_text(json.dumps(result,indent=2))
if __name__=='__main__':checks()
