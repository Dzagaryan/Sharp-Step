from analyze_geometry import *
from geometry_estimator import depths,improve_translation
from summary import summarize
ARMS=['g','s','base','z','t','zt','zt_dis','select','select_near']
def observed_relative(w,j,k,zmode,tmode):
    r,t=relative(w['visual'] if tmode else w['est'],j,k)
    d=w['newdepth'][j] if zmode else w['sd'][j]
    return map_metric(r,t,d)[0]
def direct(w,zmode,tmode):
    frames=w['ph'];out=[frames[0]];quality=[np.zeros(frames[0].shape[:2],dtype='f4')]
    for j in range(1,len(frames)):
        total=frames[j].astype('f4');weight=np.ones(frames[j].shape[:2],'f4')
        for k in range(j-1,max(-1,j-4),-1):
            m=observed_relative(w,j,k,zmode,tmode);back=observed_relative(w,k,j,zmode,tmode)
            e=np.linalg.norm(m+warp(back-GRID,m)-GRID,axis=2)
            conf=np.exp(-.5*(e/1.25)**2)*inside(m)
            sample,factor=normalized(frames[j],frames[k],m,conf,200)
            total+=factor[...,None]*sample;weight+=factor
        out.append(byte(total/weight[...,None]));quality.append((weight-1.)/min(j,3))
    return np.array(out),np.array(quality)
def estimator_inputs(w):
    # Return only sensor-visible quantities. No truth, world poses, label IDs, filenames or attributes.
    obs={k:w[k] for k in ('g','ph','right','est','sd','valid')}
    depth,rel,mask=map(np.stack,zip(*(depths(a,b) for a,b in zip(obs['ph'],obs['right']))))
    visual,matches,pre,updated=improve_translation(obs['g'],depth,rel,obs['est'])
    obs.update(newdepth=depth,confidence=rel,newvalid=mask,visual=visual,matches=matches,pre=pre,updated=updated)
    return obs
def receiver(w,modes):
    retained={}
    for m in ['g','s','base','z','t','zt','zt_dis','select','select_near']:
        if m not in modes and not (m in ('g','zt') and any(v.startswith('select') for v in modes)):continue
        if m in ('g','s'):h=np.array(observed_history(w,m))
        elif m in ('base','z','t','zt'):
            h,quality=direct(w,'z' in m,'t' in m)
        elif m=='zt_dis':
            def forward(j,k):return dis(w['g'][j],w['g'][k],observed_relative(w,j,k,True,True))
            h=np.array(produce(w['ph'],200,forward)[0])
        else:
            reliability=w['confidence']*np.clip((quality-.2)/.48,0,1)
            if m=='select_near':reliability*=np.clip((2.2-w['newdepth'])/1.2,0,1)
            h=byte(retained['g'].astype('f4')+(retained['zt'].astype('f4')-retained['g'])*reliability[...,None])
        if m in ('g','zt'):retained[m]=h
        if m in modes:yield m,h
def geom_scores(w,obs):
    d=w['depth'];near=d<1;vis=(XX_CAN-d*0+0>=27.6/d)
    ref=np.stack([relative(w['ref'],j,j-1)[1] for j in range(1,len(d))])
    data={'near1_fraction':near.mean(),'near1_stereo_overlap':vis[near].mean() if near.any() else None,
          'near1_sgbm':w['valid'][near].mean() if near.any() else None,'near1_lr':obs['newvalid'][near].mean() if near.any() else None,
          'encoder_mm':np.mean(np.linalg.norm(obs['pre']-ref,axis=1))*1000,'refined_mm':np.mean(np.linalg.norm(obs['updated']-ref,axis=1))*1000,
          'matches':np.mean(obs['matches'])}
    for reg,mask in [('all',np.ones(d.shape,bool)),('near1',near),('far',~near)]:
        for lab,z in [('ordinary',w['sd']),('enhanced',obs['newdepth'])]:
            data[reg+'_'+lab+'_invmae']=np.mean(abs(1/z[mask]-1/d[mask])) if mask.any() else None
    return data
XX_CAN=np.indices((216,384),dtype='f4')[1]
def lane(arg):
    i,phase=arg;bind(i);torch.set_num_threads(1)
    if torch.get_num_interop_threads()!=1:torch.set_num_interop_threads(1)
    bank=nn.weights(841135,['motion'])
    assigned=specs()[:15] if phase=='train' else specs()[30:45]
    right=P/'train-stereo' if phase=='train' else H/'data'
    for spec in assigned[i::4]:
        key=spec['clip_id']
        for start in (38,98):
            target=P/phase/key/f'{start}.json'
            if target.exists():continue
            w=get_window(spec,start,right_dir=right);masks=local_masks(w['depth'])
            beg=time.perf_counter_ns();obs=estimator_inputs(w);elapsed=(time.perf_counter_ns()-beg)/1.e6/12
            signs=geom_scores(w,obs);signs['new_sensor_ms']=elapsed
            rows={}
            modes=ARMS if phase=='train' else read(P/'choice.json')['evaluation_arms']
            for m,hist in receiver(obs,modes):
                x=w['x'];x[...,6:9]=hist;pred=nn.output(bank,x,200,8)['motion'];rows[m]=measure(w,pred,masks)
            write(target,dict(rows=rows,geom=signs))
        print(phase,key,flush=True)
if __name__=='__main__':
    phase=sys.argv[1]
    with ProcessPoolExecutor(4) as pool:list(pool.map(lane,[(i,phase) for i in range(4)]))
