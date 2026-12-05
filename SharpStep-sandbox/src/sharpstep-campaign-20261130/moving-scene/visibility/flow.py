import cv2
import numpy as np
from fuse import GRID, warp, inside, corrections, to8
from fast import geometry


def estimate(current,older,prior,method):
    reference = warp(older,prior)
    if method == 'farneback':
        flow = cv2.calcOpticalFlowFarneback(current,reference,None,.5,4,15,3,5,1.2,0)
    else:
        preset = cv2.DISOPTICAL_FLOW_PRESET_MEDIUM if method=='medium' else cv2.DISOPTICAL_FLOW_PRESET_FAST
        engine = cv2.DISOpticalFlow_create(preset)
        if method == 'fine':
            engine.setFinestScale(0)
        flow = engine.calc(current,reference,None)
    coords = GRID+flow
    return coords+warp(prior-GRID,coords)


def maps_and_risk(guide,ts,sensors,light,ms,method):
    gray = [cv2.cvtColor(a,cv2.COLOR_RGB2GRAY) for a in guide]
    maps = {}
    risk = [np.zeros(gray[0].shape,'f4')]
    times,arrival,omega = sensors
    for j in range(1,len(gray)):
        cutoff = ts[j]+ms/2000
        ok = arrival <= cutoff
        rot = geometry.measured_rotation(times[ok],omega[ok],ts[j-1],ts[j],cutoff)
        for t,k,angle in ((j,j-1,rot),(j-1,j,rot.T)):
            prior = geometry.rotation_map(angle)
            maps[t,k] = estimate(gray[t],gray[k],prior,method)
        here,back = maps[j,j-1],maps[j-1,j]
        fb = np.linalg.norm(here+warp(back-GRID,here)-GRID,axis=2)
        slack = cv2.blur(cv2.absdiff(guide[j],warp(guide[j-1],here)).mean(2).astype('f4'),(5,5))
        dose = light*ms/8
        sigma = 255*np.sqrt(guide[j].mean(2)/255/dose+9/dose**2)
        risk.append(np.maximum(fb/1.5,slack/(4+1.5*sigma)).astype('f4')+4*(~inside(here)))
        for k in range(j-2,max(-1,j-4),-1):
            maps[j,k] = here+warp(maps[j-1,k]-GRID,here)
            maps[k,j] = maps[k,j-1]+warp(back-GRID,maps[k,j-1])
    return maps, np.stack(risk)


def outputs(base,spatial,raw,direct,guide,ts,sensors,l,ms,selection,mode,thresh=()):
    maps,risk = maps_and_risk(guide,ts,sensors,l,ms,mode)
    _,kind,alpha = selection[str(l)]['primary'].split('/')
    residual = corrections(base,raw,direct,guide,maps,None,l,ms)[kind]
    restored = to8(base+float(alpha)*residual)
    out = {mode:restored}
    for cutoff in thresh:
        w = np.clip((risk-cutoff+.25)/.5,0,1)[...,None]
        out[f'{mode}/spatial/{cutoff}'] = to8(restored*(1-w)+spatial*w)
    return out, maps
