"""Time-align a real noisy early global-shutter image using an explicitly supported backward projection."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import time

import cv2
import numpy as np
from scipy.spatial.transform import Rotation,Slerp

ROOT=Path(__file__).resolve().parent;RUNS=ROOT.parent;PROJECT=RUNS.parent
PHASE=RUNS/'north-star-preview-phase-v1';FORK=RUNS/'north-star-preview-forks-v1'
sys.path.insert(0,str(PHASE))
import replay
from render import W,H,FX,CX,CY,Renderer,to_uint8
from tile_noise import TileNoise
from photon_restore import filter_rgb
from gather_launcher import load
import render
import scene_v2
cv2.setNumThreads(1)
scene_v2.install_renderer()
kernel=load();render.load_kernel=lambda:kernel
Y,X=np.indices((H,W),dtype='f8')
RAYS=np.stack((np.ones_like(X),(CX-X)/FX,(CY-Y)/FX),axis=-1)
K=np.array([[CX,-FX,0],[CY,0,-FX],[1,0,0]],dtype='f8')
INV_K=np.linalg.inv(K)
NAMES=('nominal','early','gyro','true_rotation','true_6dof_depth')
REGIONS=('full','partial','closer_earlier_occlusion','ambiguous_depth_edge','outside_FOV')


def read(file):
    return json.loads(file.read_text())


def write(file,data):
    file.write_text(json.dumps(data,indent=2,allow_nan=False,default=lambda a:a.item())+'\n')


def digest(a):
    return hashlib.sha256(a.tobytes()).hexdigest()


def rotation_warp(image,rel_rotation):
    sampling=K@rel_rotation@INV_K
    return cv2.warpPerspective(image,sampling,(W,H),flags=cv2.INTER_LINEAR|cv2.WARP_INVERSE_MAP,borderMode=cv2.BORDER_REPLICATE)


def depth_warp(image,old_depth,old_pos,old_rot,new_depth,new_pos,new_rot):
    corners=RAYS*new_depth[:,:,None]
    # Each row is an FLU vector. Convert new camera points into the earlier camera.
    relative=new_rot.T@old_rot
    xyz=corners@relative+(new_pos-old_pos)@old_rot
    z=xyz[:,:,0]
    u=CX-FX*xyz[:,:,1]/np.maximum(z,1e-12);v=CY-FX*xyz[:,:,2]/np.maximum(z,1e-12)
    inside=(z>0)&(u>=-1e-7)&(u<=W-1+1e-7)&(v>=-1e-7)&(v<=H-1+1e-7)
    u=np.clip(u,0,W-1);v=np.clip(v,0,H-1)
    x0=np.floor(u).astype('i4');y0=np.floor(v).astype('i4')
    du=u-x0;dv=v-y0
    rgba=np.zeros((H,W,3),'f8');accepted=np.zeros_like(z);full=np.ones_like(inside);all_nearer=np.ones_like(inside)
    tolerance=np.maximum(.010,.01*z)
    for w,sy,sx in (((1-du)*(1-dv),y0,x0),(du*(1-dv),y0,np.minimum(x0+1,W-1)),
                     ((1-du)*dv,np.minimum(y0+1,H-1),x0),(du*dv,np.minimum(y0+1,H-1),np.minimum(x0+1,W-1))):
        d=old_depth[sy,sx];active=w>1e-8
        consistent=np.abs(d-z)<=tolerance
        take=np.where(active&inside&consistent,w,0.)
        accepted+=take;rgba+=take[:,:,None]*image[sy,sx]
        full&=~active|consistent
        all_nearer&=~active|(d<z-tolerance)
    supported=accepted>0
    out=np.rint(np.clip(rgba/np.maximum(accepted,1e-12)[:,:,None],0.,255.)).astype('u1')
    unobserved=~supported
    category=np.where(~inside,4,np.where(~supported,np.where(all_nearer,2,3),np.where(full,0,1))).astype('u1')
    if unobserved.any() and supported.any():
        _,labels=cv2.distanceTransformWithLabels(unobserved.astype('u1'),cv2.DIST_L2,5,labelType=cv2.DIST_LABEL_PIXEL)
        palette=np.empty((int(labels.max())+1,3),dtype='u1');palette[labels[supported]]=out[supported]
        out[unobserved]=palette[labels[unobserved]]
    elif not supported.any():out=image.copy()
    # Recover the original pixel on a 12×16 lattice by a separate world-coordinate route.
    back=((xyz[::18,::24]@old_rot.T+old_pos)-new_pos)@new_rot
    ku=CX-FX*back[:,:,1]/back[:,:,0];kv=CY-FX*back[:,:,2]/back[:,:,0]
    error=max(np.max(np.abs(ku-X[::18,::24])),np.max(np.abs(kv-Y[::18,::24])))
    return out,category,float(error)


def radiance(view,poses,c):
    u=c+((np.arange(24)+.5)/24-.5)*.008
    acc=np.zeros((H,W,3),dtype='f8')
    for p,r in zip(*poses(u)):
        view.paint(p,r);acc+=view.linear
    return acc/24


def case_score(name):
    source=FORK/'cases'/name;records=read(source/'vision/photon-stages.json');seed=read(source/'vision/controller.json')['seed']
    actual={r['frame_id']:r for r in records['frames']}
    with np.load(source/'physics/trajectory.npz') as data:
        t=data['time_s'];p=data['camera_position_m'][0];quats=data['camera_orientation_wxyz'][0];imu=data['imu'][0,:,:3]
    timeline=Slerp(t,Rotation.from_quat(quats[:,[1,2,3,0]]))
    def poses(u):return np.stack([np.interp(u,t,b) for b in p.T],axis=-1),timeline(u).as_matrix()
    view=Renderer.from_pose(p[0],timeline(0).as_matrix(),seed)
    noise=TileNoise(seed,1000,'serial',pin=False);centers=(np.arange(36,48)+.5)/30;shift=-replay.OFFSETS['early']
    sharp={'early':[],'nominal':[]};depth={'early':[],'nominal':[]};outputs={k:[] for k in NAMES}
    refs={k:poses(centers+off) for k,off in replay.OFFSETS.items()}
    stats=[];matches=[];errors=[];identity_matches=0;region_summary={k:dict(n=0,abs_rgb=0,sq_rgb=0) for k in REGIONS}
    for frame,c in zip(range(36,48),centers):
        raw_frames={}
        for mode,off in replay.OFFSETS.items():
            pp,rr=poses(np.array([c+off]));view.paint(pp[0],rr[0])
            sharp[mode].append(to_uint8(view.linear));depth[mode].append(view.depth.copy())
            lin=radiance(view,poses,c+off)
            noise.prepare(frame,8);raw=noise.acquire(lin,frame,8);raw_frames[mode]=raw
            outputs[mode].append(filter_rgb(raw,1000,8))
            if mode=='nominal' and actual[frame]['exposure_ms']==8:
                if digest(raw)!=actual[frame]['noisy_rgb_sha256'] or digest(to_uint8(lin))!=actual[frame]['integrated_rgb_sha256']:raise ValueError('Mismatch with physically acquired frame')
                matches.append(frame)
        i=frame-36;pe,re=refs['early'][0][i],refs['early'][1][i];pn,rn=refs['nominal'][0][i],refs['nominal'][1][i]
        img=outputs['early'][-1];d0=depth['early'][-1];d1=depth['nominal'][-1]
        ident,cat0,_=depth_warp(img,d0,pe,re,d0,pe,re)
        if not np.array_equal(ident,img) or not np.all(cat0==0):raise ValueError('Identity should yield complete support and identical RGB')
        identity_matches+=1
        u=c-shift+.004;indices=np.flatnonzero((np.rint(t/.005).astype(int)%20==0)&(t+.020<=u+1e-9));j=indices[-1]
        start=time.perf_counter_ns();gy=rotation_warp(img,Rotation.from_rotvec(imu[j]*shift).as_matrix());gy_ms=(time.perf_counter_ns()-start)*1e-6
        start=time.perf_counter_ns();rot=rotation_warp(img,re.T@rn);rotation_ms=(time.perf_counter_ns()-start)*1e-6
        start=time.perf_counter_ns();warped,cat,back=depth_warp(img,d0,pe,re,d1,pn,rn);warp_ms=(time.perf_counter_ns()-start)*1e-6
        outputs['true_rotation'].append(rot);outputs['gyro'].append(gy);outputs['true_6dof_depth'].append(warped)
        if not np.isfinite(warped).all() or back>=1e-5:raise ValueError('Missing output color or reprojection QA failed')
        truth=sharp['nominal'][-1];pix_diff=warped.astype('i4')-truth
        bins=np.bincount(cat.ravel(),minlength=len(REGIONS))
        for idx,region in enumerate(REGIONS):
            ds=pix_diff[cat==idx].astype('i8')
            region_summary[region]['n']+=int(bins[idx]);region_summary[region]['abs_rgb']+=int(abs(ds).sum());region_summary[region]['sq_rgb']+=int((ds*ds).sum())
        row=dict(frame=frame,early_center_s=c-shift,nominal_center_s=c,gyro_measured_s=float(t[j]),gyro_available_s=float(t[j]+.020),
                 regions={s:int(n) for s,n in zip(REGIONS,bins)},actual_SGS8_sha=frame in matches,gyro_ms=gy_ms,true_rotation_ms=rotation_ms,true_6dof_ms=warp_ms,
                 back_projection_px=back,output_shas={k:digest(outputs[k][-1]) for k in NAMES})
        stats.append(row)
        if frame==36:
            outfile=ROOT/'examples';outfile.mkdir(exist_ok=True)
            for k,arr in (('nominal',outputs['nominal'][-1]),('early',img),('warped',warped),('nominal-reference',truth)):
                cv2.imwrite(str(outfile/f'{name}-{k}.png'),cv2.cvtColor(arr,cv2.COLOR_RGB2BGR))
            cv2.imwrite(str(outfile/f'{name}-regions.png'),cat)
    noise.close();out={k:np.stack(arr) for k,arr in outputs.items()}
    common=replay.metrics(np.stack(sharp['nominal']),np.stack(depth['nominal']),*refs['nominal'],out)
    own=replay.metrics(np.stack(sharp['early']),np.stack(depth['early']),*refs['early'],{'early':out['early']})
    for rec,mode,images in ((common,'nominal',out),(own,'early',{'early':out['early']})):
        ref=np.stack(sharp[mode])
        for k,img in images.items():
            mse=((img.astype('f4')-ref)**2).mean(axis=(1,2,3),dtype=np.float64)
            rec['scores'][k]['full_psnr']=float(np.mean(10*np.log10(255**2/mse)))
    archived=read(PHASE/'scores'/f'{name}.json')
    for ds,ref in ((common,archived['common']),(own,archived['own_early'])):
        if ds['eligible']!=ref['eligible']:raise ValueError('Historical eligibility mismatch')
        for mode,metrics in ref['scores'].items():
            for k,v in metrics.items():errors.append(abs(v-ds['scores'][mode][k]))
    if max(errors)>1e-6 or len(matches)!=len(archived['native_gs8_matches']):raise ValueError(f'Historical scores mismatch {max(errors)}')
    return dict(name=name,common=common,own_early=own,native_gs8_matches=matches,historical_score_abs_error=max(errors),
                identity_full_rgb=identity_matches,region_summary=region_summary,frames=stats)


def summarize(rows):
    keys=('epe','retention','psnr','full_psnr')
    methods={k:{m:float(np.mean([r['common']['scores'][k][m] for r in rows])) for m in keys} for k in NAMES}
    own={m:float(np.mean([r['own_early']['scores']['early'][m] for r in rows])) for m in keys}
    base=methods['nominal'];early=methods['early']
    for k in NAMES:
        b=methods[k];reduced=early['epe']-b['epe']
        pe=base['epe']-b['epe'];ret=b['retention']-base['retention'];p=b['psnr']-base['psnr'];full=b['full_psnr']-base['full_psnr']
        g=bool(ret>=-.03 and p>=-.10 and full>=-.10)
        b.update(epe_reduction_vs_unwarped=reduced,epe_gain_vs_nominal=pe,retention_delta_vs_nominal=ret,delta_crop_psnr_vs_nominal=p,
                 delta_full_psnr_vs_nominal=full,closed_EPE_gap_fraction=reduced/(early['epe']-base['epe']),
                 engineering_quality_success=bool(g and pe>=-.020 and reduced>0),scientific_gain_vs_nominal=bool(g and pe>=.020))
    pixels=sum(r['region_summary'][k]['n'] for r in rows for k in REGIONS)
    assert pixels==len(rows)*12*H*W
    total_sq=sum(r['region_summary'][k]['sq_rgb'] for r in rows for k in REGIONS)
    regions={}
    for k in REGIONS:
        n=sum(r['region_summary'][k]['n'] for r in rows);a=sum(r['region_summary'][k]['abs_rgb'] for r in rows)
        q=sum(r['region_summary'][k]['sq_rgb'] for r in rows)
        regions[k]=dict(n=n,fraction=n/pixels,mae_rgb=a/(3*n) if n else None,psnr_region_db=10*np.log10(255**2/(q/(3*n))) if n and q else None,
                        fraction_squared_error=q/total_sq)
    d=sum(rec['fraction'] for k,rec in regions.items() if k in ('full','partial'))
    frames=[f for row in rows for f in row['frames']]
    timing={k:dict(median_ms=float(np.median([f[k] for f in frames])),p95_ms=float(np.quantile([f[k] for f in frames],.95,method='inverted_cdf'))) for k in ('gyro_ms','true_rotation_ms','true_6dof_ms')}
    return dict(design_sha256=hashlib.sha256((ROOT/'DESIGN.md').read_bytes()).hexdigest(),methods=methods,early_evaluated_at_own_center=own,per_pixel_regions=regions,
        directly_supported_fraction=d,filled_fraction=1-d,full_pixel_count=pixels,frames=len(frames),timing_cpu=timing,application_phase_lead_ms=32/3,
        nominal_eligible_near_tracks=sum(r['common']['eligible'] for r in rows),own_early_eligible_near_tracks=sum(r['own_early']['eligible'] for r in rows),
        actual_nominal_GS8_hashes=sum(len(r['native_gs8_matches']) for r in rows),max_abs_historical_score_error=max(r['historical_score_abs_error'] for r in rows),
        bitwise_identity_frames=sum(r['identity_full_rgb'] for r in rows),max_independent_back_projection_px=max(f['back_projection_px'] for f in frames),
        per_case={r['name']:dict(output=r['common']['scores']['true_6dof_depth'],nominal=r['common']['scores']['nominal'],early=r['common']['scores']['early'],
                     filled_fraction=sum(r['region_summary'][k]['n'] for k in REGIONS[2:])/(12*H*W)) for r in rows})


def report(d):
    s=d['methods'];w=s['true_6dof_depth'];n=s['nominal'];e=s['early'];o=d['early_evaluated_at_own_center']
    f=lambda x,k=3:f'{x:.{k}f}'.replace('.',',')
    lines=['# Перепроекция ранней экспозиции в номинальный момент','',
        f"Для 108 кадров на девяти физических траекториях смещение экспозиции на 10⅔ мс без коррекции даёт ошибку ближнего трекинга {f(e['epe'])} px192. Перенос реального шумного RGB с использованием истинных поз и осевой глубины обоих моментов дал **{f(w['epe'])} px192** против **{f(n['epe'])} px192** у номинального GS8. Это устранило {f(100*w['closed_EPE_gap_fraction'],1)}% дополнительной ошибки. PSNR crop8 после переноса составляет {f(w['psnr'],2)} дБ против {f(n['psnr'],2)} дБ у номинального GS8. Вывод основан на всём выходном изображении, включая заполненные пиксели.",'',
        '| Сборка, все выходы в номинальном времени | Ближняя EPE, px192 ↓ | Удержание | PSNR crop8, дБ | PSNR full, дБ |','|---|---:|---:|---:|---:|']
    names={'nominal':'GS8 в номинальный момент','early':'Ранний GS8 без переноса','gyro':'Ранний RGB + доставленная IMU','true_rotation':'Только истинная относительная ориентация','true_6dof_depth':'Истинные две 6DoF-позы и глубины'}
    for k,title in names.items():
        v=s[k];lines.append(f"| {title} | {f(v['epe'],5)} | {f(100*v['retention'],2)}% | {f(v['psnr'])} | {f(v['full_psnr'])} |")
    lines+=['',f"Если оценивать ранний GS8 в момент его собственной экспозиции, получаются EPE {f(o['epe'],5)}, удержание {f(100*o['retention'],2)}% и PSNR crop8 {f(o['psnr'],3)} дБ. На общем номинальном времени использованы {d['nominal_eligible_near_tracks']} допустимых ближних стартов. Зарегистрированная инженерная компенсация {'прошла' if w['engineering_quality_success'] else 'не прошла'} допуски к номинальному изображению: разница EPE {f(-w['epe_gain_vs_nominal'],5)} px192 при лимите +0,020, удержание {f(100*w['retention_delta_vs_nominal'],2)} п.п. при допуске −3, PSNR {f(w['delta_crop_psnr_vs_nominal'],3)} дБ crop и {f(w['delta_full_psnr_vs_nominal'],3)} дБ full при допуске −0,10 дБ. Более строгая цель преимущества EPE на +0,020 {'достигнута' if w['scientific_gain_vs_nominal'] else 'не достигнута'}.",'',
        '| Видимость источника при переносе | Доля всех пикселей | Средняя абсолютная ошибка RGB, уровней | Доля квадратной ошибки |','|---|---:|---:|---:|']
    categories={'full':'Полная глубинная опора','partial':'Частичная опора по соседям','closer_earlier_occlusion':'Подтверждённая дизокклюзия','ambiguous_depth_edge':'Неподдержанная граница глубины','outside_FOV':'Вышел за поле раннего кадра'}
    for k,title in categories.items():
        z=d['per_pixel_regions'][k];lines.append(f"| {title} | {f(100*z['fraction'],3)}% | {f(z['mae_rgb'],2) if z['mae_rgb'] is not None else '—'} | {f(100*z['fraction_squared_error'],2)}% |")
    lines+=['',f"Из {d['full_pixel_count']:,} пикселей {f(100*d['directly_supported_fraction'],3)}% имели опору в раннем кадре и {f(100*d['filled_fraction'],3)}% получили цвет ближайшего поддержанного пикселя. Измеренная дизокклюзия требует, чтобы все соседи исходного RGB соответствовали более близкой поверхности. Размытый цвет и шум ранней экспозиции сохраняются и на поддержанных поверхностях; исправление положения точки не обращает интегрирование света за 8 мс.",'',
        '| Перенос на одном CPU-потоке | p50, мс | p95, мс |','|---|---:|---:|']
    for k,title in [('gyro_ms','Доставленная IMU'),('true_rotation_ms','Истинная ориентация'),('true_6dof_ms','Истинная геометрия, включая QA обратной проекции')]:
        z=d['timing_cpu'][k];lines.append(f"| {title} | {f(z['median_ms'])} | {f(z['p95_ms'])} |")
    lines+=['','Скорости измерены при повторной обработке в памяти на E-ядрах; они не включают доставку камеры, получение карты глубины, очередь и команду роботу. Параметры истинной номинальной геометрии доступны оценщику после наступления номинального времени. Интервал 10⅔ мс — разница центров экспозиции. Низкая вычислительная цена гомографии по IMU отдельно измеряет практическую сборку.', '',
        f"Сверка восстановила {d['actual_nominal_GS8_hashes']} изначально зарегистрированных GS8 по SHA фотонного кадра и линейного интеграла. Клиповые показатели обеих исходных фаз и собственные ранние метрики совпали с предыдущим исследованием с максимальной абсолютной ошибкой {d['max_abs_historical_score_error']:.3g}. Для всех {d['bitwise_identity_frames']} кадров нулевой перенос вернул побайтово идентичный RGB по всей области. Максимальная обратная ошибка решётки лучей {d['max_independent_back_projection_px']:.2g} px. Проверка охватывает только эту геометрическую модель и три начальных состояния Go2.",'',
        '[Регистрация](DESIGN.md) · [Полные результаты](results.json) · [Покадровая проверка](scores/) · [Примеры RGB и карта опоры](examples/)']
    (ROOT/'README.md').write_text('\n'.join(lines)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--case');p.add_argument('--finish',action='store_true');args=p.parse_args()
    out=ROOT/'scores';out.mkdir(exist_ok=True)
    if args.finish:
        files=sorted(out.glob('fork-*.json'));assert len(files)==9
        data=summarize([read(f) for f in files]);write(ROOT/'results.json',data);report(data)
    else:
        row=case_score(args.case);write(out/(args.case+'.json'),row);print(args.case,row['common']['scores']['true_6dof_depth'],flush=True)
