"""Camera-only corner features, geometry-supervised patch calibration, and causal full RGB output."""
from pathlib import Path
import sys
import cv2
import numpy as np

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from experiment import gray,gaussian,blend,luminance
NAMES=('intensity','std','grad','anisotropy','cos2theta','sin2theta','lambda_min','lambda_max',
       'laplacian','distance_to_boundary','x','y','radius','gyro_x','gyro_y','gyro_length')
TAGS=('photon','gauss1','gauss16')
RADII=(5,9,16)
RULES=[f'{base}-{r}-{inner}' for base in ('specialist','photon') for r in RADII for inner in (*TAGS,'learned')]
def box(x):return cv2.boxFilter(x,-1,(15,15),normalize=True,borderType=cv2.BORDER_REFLECT_101)
def describe(y,field,pts):
    if not len(pts):return np.empty((0,len(NAMES)))
    x=y.astype('f4')/255;mean=box(x);std=np.sqrt(np.maximum(0,box(x*x)-mean**2))
    gx=cv2.Sobel(x,cv2.CV_32F,1,0,ksize=3,scale=.125);gy=cv2.Sobel(x,cv2.CV_32F,0,1,ksize=3,scale=.125)
    xx,xy,yy=box(gx*gx),box(gx*gy),box(gy*gy)
    dif=np.hypot(xx-yy,2*xy);sm=xx+yy;norm=dif+1e-7
    ix,iy=np.rint(pts).astype(int).T
    ix=np.clip(ix,0,y.shape[1]-1);iy=np.clip(iy,0,y.shape[0]-1)
    xnorm=ix/(y.shape[1]-1);ynorm=iy/(y.shape[0]-1)
    derivative=[mean,std,box(np.hypot(gx,gy)),dif/(sm+1e-7),(xx-yy)/norm,2*xy/norm,(sm-dif)*.5,(sm+dif)*.5,
                box(np.abs(cv2.Laplacian(x,cv2.CV_32F,ksize=3)))]
    result=[a[iy,ix] for a in derivative]
    g=field[:,iy,ix].astype('f4')-128
    result+= [np.minimum.reduce([xnorm,ynorm,1-xnorm,1-ynorm]),xnorm,ynorm,np.hypot(xnorm-.5,ynorm-.5),*g,np.hypot(*g)]
    feat=np.stack(result,axis=1)
    assert feat.shape[1]==len(NAMES) and np.isfinite(feat).all()
    return feat
def fit(X,R,route):
    # Adding a common error at a landmark changes no preferred method.
    target=R-R[:,:1]
    best=R.argmin(axis=1);classes=np.bincount(best,minlength=3)
    weight=1/np.maximum(classes[best],1)
    for key in np.unique(route):
        selected=route==key
        weight[selected]/=weight[selected].sum()
    mu=np.average(X,axis=0,weights=weight)
    sd=np.maximum(np.sqrt(np.average((X-mu)**2,axis=0,weights=weight)),1e-5)
    standardized=(X-mu)/sd
    intercept=np.average(target,axis=0,weights=weight)
    coef=np.linalg.solve((standardized.T*weight)@standardized+np.eye(X.shape[1]),
                         (standardized.T*weight)@(target-intercept))
    return dict(mu=mu.tolist(),sd=sd.tolist(),coef=coef.tolist(),intercept=intercept.tolist(),features=list(NAMES),classes=classes.tolist())
def predict(model,x):
    return ((((x-np.asarray(model['mu']))/model['sd'])@np.asarray(model['coef']))+model['intercept']).argmin(axis=1)
def masks(y,g,model):
    h,w=y.shape;bounds=np.zeros((h,w),'u1');bounds[9:-9,9:-9]=255
    corners=cv2.goodFeaturesToTrack(y,maxCorners=96,qualityLevel=.02,minDistance=6,mask=bounds)
    if corners is None:return np.full((h,w),1e3,'f4'),np.zeros((h,w),'u1'),0
    points=corners[:,0];ix,iy=np.rint(points).astype(int).T
    x=describe(y,g,points)
    choice=predict(model,x)
    seeds=np.full((h,w),255,'u1');seeds[iy,ix]=0
    dist,labels=cv2.distanceTransformWithLabels(seeds,cv2.DIST_L2,5,labelType=cv2.DIST_LABEL_PIXEL)
    lut=np.zeros(int(labels.max())+1,'u1');lut[labels[iy,ix]]=choice
    return dist,lut[labels],len(points)
def inputs(photon,specialist,guide,model):
    y=gray(photon);spec=gray(specialist)
    options=[y,gaussian(y,1.),gaussian(y,1.6)]
    dist,choice,n=masks(y,guide,model)
    best=np.choose(choice,options)
    return y,spec,{**dict(zip(TAGS,options)),'learned':best},dist,n
def apply(spec,p,tag):
    y,sy,options,dist,_=p
    if tag=='g0':return luminance(spec,y)
    base,r,method=tag.split('-')
    alpha=np.clip((float(r)+1.-dist)/2.,0.,1.)
    goal=blend(sy if base=='specialist' else y,options[method],alpha)
    return luminance(spec,goal)
