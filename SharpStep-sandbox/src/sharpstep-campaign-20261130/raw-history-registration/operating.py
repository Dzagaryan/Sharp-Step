"""One front-facing CFA camera + received telemetry -> RGB color revisions. No reference images or poses."""
from work import apply
from geometry_measured import *
EXPOSED=('time_s','imu_measured_s','imu_available_s','imu','proprioception_measured_s','proprioception_available_s','joints','contacts_n','body_command_available_s','body_command_m_s_rad_s')
def sensor_history(z):
    # Explicitly copy only the enumerated available channels; all simulation camera/reference keys are inaccessible here.
    v={k:z[k] for k in EXPOSED}
    cfg=raw.rd(B/'odometry-restoration/fk.json');alignment=raw.rd(B/'odometry-restoration/clock-selection.json')
    pars=np.array(cfg['params']);path,left=fx.shifts(v,pars,cfg['threshold_n'],alignment['alpha'],alignment['beta'])
    _,cmd,_=fx.streams(v,pars,cfg['threshold_n'])
    cmd_path=fx.DeadReckoning(cmd.t,path.w.copy(),cmd.v.copy());cmd_left=fx.DeadReckoning(cmd.t,left.w.copy(),cmd.v.copy())
    return path,left,cmd_path,cmd_left,fx.dev.bank.reference.sensors(v)
def center_and_shutter(sensor,ts):
    path,left,cmd,cmdleft,sens=sensor;positions=[];rots=[];cpos=[];crot=[];b=[];ages=[]
    for j,t in enumerate(ts):
        cut=t+.010
        p,r=fx.causal_pose(path,left,np.asarray([t]),cut);positions.append(p[0]);rots.append(r[0])
        pp,rr=fx.causal_pose(cmd,cmdleft,t+raw.SAMPLE*.020,cut);b.append(np.asarray(fx.lookups(pp,rr,2.),'f4'))
        cpos.append(pp[2]);crot.append(rr[2])
        ages.append(float(cut-sens[1][np.searchsorted(sens[1],cut+1e-12,'right')-1]))
    return b,(np.stack(positions),np.stack(rots)),(np.stack(cpos),np.stack(crot)),ages
def predict(sensor,codes,ts,net,post,methods=None):
    methods=methods or ['base','post-visual','rgb-past','raw-past','dis','half','half-direct','rot-only','cmd4','fixed4','sweep']
    st=time.perf_counter();lin=fx.iv.corrected(codes);r8=raw.to8(lin);_,aware=fx.iv.stream(r8,50,20)
    guide=aware[...,3:6].copy();gray=[cv2.cvtColor(a,cv2.COLOR_RGB2GRAY) for a in guide]
    with raw.torch.inference_mode():base=fx.iv.ev.output(net,aware,50,20,'video')
    timings={'compact_and_features_ms_frame':1000*(time.perf_counter()-st)/len(ts)}
    first=time.perf_counter();b,est,cmd,ages=center_and_shutter(sensor,ts);timings['poses_and_psf_ms_frame']=1000*(time.perf_counter()-first)/len(ts)
    results={'base':base} if 'base' in methods else {};pairs=[v for j in range(len(ts)) for k in range(max(0,j-3),j) for v in ((k,j),(j,k))]
    def proj(pose,inv):return {(i,j):project_coords(pose,i,j,inv if np.isscalar(inv) else inv[i])[0] for i,j in pairs}
    if 'post-visual' in methods:results.update(raw.light_posts(base,guide,ts,20,{'visual':post['visual']}))
    dis=None
    for mode in methods:
        if mode in ('base','post-visual'):continue
        begin=time.perf_counter()
        if mode in ('raw-past','rgb-past','dis'):
            if dis is None:dis=adjacent(gray,old_priors(sensor[-1],ts),'dis')
            m=dis
            if mode!='dis':
                if 'raw-past' not in results and 'rgb-past' not in results:
                    cc=raw.corrections(base,r8,aware[...,:3].copy(),guide,m,None,50,20)
                    results['raw-past']=raw.to8(base+cc['samples_past']*.25);results['rgb-past']=raw.to8(base+cc['interpolated']*.25);del cc
                continue
        elif mode=='half':m=adjacent(gray,old_priors(sensor[-1],ts),'half')
        elif mode=='half-direct':m=direct(gray,proj(est,0.),'half')
        elif mode=='fixed4':m=proj(est,.25)
        elif mode=='cmd4':m=proj(cmd,.25)
        elif mode=='rot-only':m=proj(est,0.)
        elif mode=='sweep':
            ds,cf=depth_sweep(gray,est);m=proj(est,ds)
        else:raise ValueError(mode)
        mapped=time.perf_counter()
        results[mode]=apply(base,lin,codes,guide,m,None,b)
        timings[mode+'_map_ms_frame']=1000*(mapped-begin)/len(ts)
        timings[mode+'_inverse_ms_frame']=1000*(time.perf_counter()-mapped)/len(ts)
    return results,timings,ages
