"""Linear FK, local leg Jacobians and weighted support transfer for the actuator intervention."""
import numpy as np
from scipy.linalg import solve

def basis(q):
    h,t,k=q[...,0],q[...,1],q[...,2]
    sh,ch=np.sin(h),np.cos(h)
    st,ct=np.sin(t),np.cos(t)
    sk,ck=np.sin(t+k),np.cos(t+k)
    return np.stack((np.ones_like(h),sh,ch,st,ct,sk,ck,sh*st,sh*ct,sh*sk,sh*ck,ch*st,ch*ct,ch*sk,ch*ck),axis=-1)
def flip_legs(g):
    return g[:,:12].reshape(-1,3,4).transpose(0,2,1)
def fit_fk(g):
    q=flip_legs(g);foot=g[:,24:36].reshape(-1,4,3)
    coefficients=[];conditions=[]
    for j in range(4):
        x=basis(q[:,j])
        coef,_,_,singular=np.linalg.lstsq(x,foot[:,j],rcond=1e-10)
        coefficients.append(coef);conditions.append(float(singular[0]/singular[-1]))
    return np.stack(coefficients),conditions
def xyz(q,coefs):
    return np.einsum('nli,lij->nlj',basis(q),coefs)
def skew(r):
    a=np.zeros((*r.shape[:-1],3,3));x,y,z=r[...,0],r[...,1],r[...,2]
    a[...,0,1]=-z;a[...,0,2]=y;a[...,1,0]=z;a[...,1,2]=-x;a[...,2,0]=-y;a[...,2,1]=x
    return a
def armpaths(g,fk):
    g=g.astype(float);q=flip_legs(g)
    f=g[:,24:36].reshape(-1,4,3)
    d=g[:,48:60]-g[:,36:48]
    leg=d.reshape(-1,3,4).transpose(0,2,1)
    # Symmetric finite differences at the observed current q, never taking a future point.
    derivative=(xyz(q+leg*.0001,fk)-xyz(q-leg*.0001,fk))/.0002
    finite=xyz(q+leg,fk)-xyz(q,fk)
    contact=np.clip(g[:,60:64]/55.,0,1);mean=np.clip(g[:,64:68]/55.,0,1);old=np.clip(g[:,68:72]/55.,0,1)
    imp20=g[:,87:91];imp50=g[:,91:95]
    features=[];conds=[]
    A=np.concatenate((np.broadcast_to(np.eye(3),(*f.shape[:-1],3,3)),-skew(f)),axis=-1)
    for wt in (mean,contact,.25+.75*mean,imp20,imp50):
        gram=np.einsum('nlji,nljk,nl->nik',A,A,wt)
        rhs=-np.einsum('nlji,nlj,nl->ni',A,derivative,wt)
        regular=gram+np.diag([.035,.035,.035,.006,.006,.006])[None]
        pose=np.linalg.solve(regular,rhs[...,None])[...,0]
        features.append(pose);conds.append(np.linalg.cond(regular))
    flatten=lambda x:x.reshape(len(g),-1)
    phys=np.concatenate([d,flatten(mean[...,None]*derivative),flatten(contact[...,None]*derivative),
                         flatten(derivative),flatten((mean-old)[...,None]*derivative),np.sum(np.cross(f,derivative),axis=1),
                         np.sum(derivative*(1-mean)[...,None],axis=1),*features],axis=1)
    interactions=np.concatenate([d,flatten(leg*mean[...,None]),flatten(leg*contact[...,None]),
                                flatten(leg*(mean-old)[...,None]),flatten(leg*np.tanh(q)),flatten(leg*np.tanh(g[:,12:24].reshape(-1,3,4).transpose(0,2,1)/4.)),
                                flatten(leg*np.tanh((g[:,36:48]-g[:,:12]).reshape(-1,3,4).transpose(0,2,1)/.2)),
                                flatten(leg*np.tanh(g[:,72:75])[:,None,:])],axis=1)
    stats=dict(fk_error=np.linalg.norm(xyz(q,fk)-f,axis=2).mean(axis=1),local_difference=np.linalg.norm(derivative-finite,axis=2).mean(axis=1),
               transfer_size=np.linalg.norm(finite,axis=2).mean(axis=1),support_condition=conds[0])
    impact=np.concatenate([phys,flatten(imp20[...,None]*derivative),flatten(imp50[...,None]*derivative),
                           flatten((imp50-mean)[...,None]*derivative),flatten(g[:,83:87,None]*derivative),
                           flatten(leg*np.tanh(g[:,79:83,None]*3.))],axis=1)
    return dict(word=d,contact=phys,regularized=interactions,impact=impact),stats
