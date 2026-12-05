#!/usr/bin/env python3
"""Read-only, repeatable evidence audit. Exit 1 for mismatches, 2 for required pending evidence."""
import argparse
import csv
import hashlib
import itertools
import json
import re
import tarfile
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath
from urllib.parse import unquote
import numpy as np
import followup_checks as extended
import camera_student_checks
import closing_checks
import gain_checks

HERE=Path(__file__).resolve().parent
BASE=HERE.parent
RUNS=BASE.parent
LEVELS=('50','200','1000')
def read(p):return json.loads(Path(p).read_text())
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def require(value,detail):
    if not value:raise ValueError(detail)
def near(a,b,detail,eps=1e-8):
    require(np.allclose(a,b,rtol=0,atol=eps,equal_nan=False),f'{detail}: {a} versus {b}')
def completion(path,n,observed):
    if not path.is_file():
        require(observed<=n,f'too many artifacts: {observed}/{n}')
        raise BlockingIOError(f'{observed}/{n} artifacts; missing {path.relative_to(BASE)}')
def route_record(path,route,start):
    r=read(path);require(r['route']==route and r['start']==start,str(path));return r['results']

def legacy():
    files=(HERE/'inputs.sha256').read_text().splitlines();size=0
    for line in files:
        want,rel=line.split('  ',1);p=RUNS/rel
        require(sha(p)==want,rel);size+=p.stat().st_size
    rows=defaultdict(list)
    with (HERE/'paired.csv').open() as f:
        for r in csv.DictReader(f):rows[r['contrast']].append((r['id'],float(r['gain'])))
    from scipy.stats import beta
    stats=read(HERE/'stats.json');require(set(stats)==set(rows),'missing legacy contrast')
    for k,data in rows.items():
        s=stats[k];vals=np.asarray([v for _,v in data]);require(len({u for u,_ in data})==s['n']==len(vals),k)
        near(vals.mean(),s['mean'],k)
        require(int(np.sum(vals>1e-10))==s['wins'] and int(np.sum(np.abs(vals)<=1e-10))==s['ties'],k)
        near(np.quantile(vals,[.1,.5,.9]),s['q10_q50_q90'],k)
        if s['cp95'] is not None:
            w=s['wins'];n=len(vals);bounds=[0 if w==0 else beta.ppf(.025,w,n-w+1),1 if w==n else beta.ppf(.975,w+1,n-w)]
            near(bounds,s['cp95'],k+' exact binomial')
    return dict(hashed_inputs=len(files),bytes=size,paired_contrasts=len(rows),paired_units=sum(map(len,rows.values())))

def links():
    docs=set(BASE.rglob('README.md'))|{BASE/k for k in ['ARTICLE.md','RESULTS.md','CAMPAIGN.md','RESEARCH_HANDOFF.md','claim-ledger/SOURCES.md','claim-ledger/CONTRASTS.md','claim-ledger/MULTIPLICITY.md','claim-ledger/CAMPAIGN-ACCEPTANCE.md']}
    broken=[];n=0;ext=0
    for p in sorted(docs):
        for a,b in re.findall(r'\[[^\]\n]+\]\((?:<([^>]+)>|([^\s\)]+))\)',p.read_text()):
            target=unquote((a or b).split('#')[0])
            if not target:continue
            if '://' in target or target.startswith('mailto:'):ext+=1;continue
            n+=1
            if not (p.parent/target).exists():broken.append([str(p.relative_to(BASE)),target])
    require(not broken,'broken local evidence links: '+str(broken[:20]))
    return dict(markdown_documents=len(docs),existing_local_links=n,external_links_excluded=ext)

def packages():
    config={
       'twist-transfer/sharpstep-go2-forecast.tar.gz':('go2_forecast','portable-verification.json','archive_sha256'),
       'physical-twist-forecast/calibration-cost/sharpstep-anymal-forecast.tar.gz':('anymal_forecast','portable-results.json','archive'),
       'fast-restoration/sharpstep-video-cpu.tar.gz':('portable','portable-verification.json',None),
       'camera-domain-training/sharpstep-camera-calibrated-video.tar.gz':('portable','runtime-results.json','archive_sha256'),
       'cfa-restoration/sharpstep-rggb-cpu.tar.gz':('raw_camera','portable-results.json','archive_sha256'),
       'cfa-camera-transfer/sharpstep-camera-trained-rggb-cpu.tar.gz':('raw_camera','portable-results.json','sha256'),
       'mosaic-fusion/runtime/mosaic-rggb12-runtime.tar.gz':('mosaic_runtime','package-check.json',None)}
    result={}
    for rel,(prefix,source,digestkey) in config.items():
        p=BASE/rel;s=read(p.parent/source);digest=sha(p)
        if digestkey:require(digest==s[digestkey],f'archive SHA {rel}')
        members={}
        with tarfile.open(p) as t:
            for info in t:
                path=PurePosixPath(info.name)
                require(info.isfile() and path.parts[0]==prefix and '..' not in path.parts and not path.is_absolute(),info.name)
                name=str(path.relative_to(prefix));require(name not in members,f'duplicate {name}')
                members[name]=t.extractfile(info).read()
        require(members,'empty package')
        validated=set()
        if 'calibrated-video' in rel:
            calib=json.loads(members['calibration.json'])
            require(calib['model_sha256']==sha(p.parent/'weights/train/clean.pt'),'camera-domain source weight')
            for n in ('__init__.py','runtime.py','history.py','photon.cpp'):
                require(members[n]==(BASE/'fast-restoration/portable'/n).read_bytes(),n);validated.add(n)
            require(s['max_lsb']<=1,'camera domain runtime tolerance');validated.add('calibration.json')
        elif prefix=='mosaic_runtime':
            require((p.parent/'package.sha256').read_text().split()[0]==digest,'mosaic package SHA')
            sums={line.split('  ',1)[1]:line.split('  ',1)[0] for line in members['SHA256SUMS'].decode().splitlines()}
            require(set(sums)==set(members)-{'SHA256SUMS'},'incomplete embedded manifest')
            for n,h in sums.items():
                require(hashlib.sha256(members[n]).hexdigest()==h,n)
                src=BASE/'cfa-restoration'/n if n.startswith('raw_camera/') else p.parent.parent/n if n=='selection.json' else p.parent/n
                require(members[n]==src.read_bytes(),str(src));validated.add(n)
            require(s['colors']==12*384*216*3 and s['max_lsb']<=1 and s['deadline_zero_rejected'],'mosaic interface')
        else:
            for n,data in members.items():
                require(data==(p.parent/prefix/n).read_bytes(),f'source/archive mismatch {rel}/{n}');validated.add(n)
            if 'files' in s:
                for n,h in s['files'].items():require(hashlib.sha256(members[n]).hexdigest()==h,n)
        if 'camera-trained-rggb' in rel:
            c=json.loads(members['calibration.json']);fd=read(p.parent/'design.json')['folds']
            require(c['train']==fd['train'] and c['test']==fd['holdout']==s['test_missions'],'camera CFA train/test packaging')
            require(c['model_sha256']==sha(p.parent/'weights/train/y.pt'),'wrong camera CFA source weight')
            require(s['values']==144*216*384*3 and s['raw8_identical'] and s['max_lsb']==1,'camera CFA exported runtime')
        result[rel]=dict(bytes=p.stat().st_size,sha256=digest,files=len(members),source_or_manifest_files=len(validated),execution_record=source)
    result.update(extended.recent_packages(BASE))
    result.update(extended.observer_packages(BASE))
    result.update(extended.adaptive_and_pixel_packages(BASE))
    result.update(extended.early_pixel_package(BASE))
    result.update(camera_student_checks.archive(BASE))
    result.update(extended.native_and_embedded_packages(BASE))
    gain_name='sensor-gain/sharpstep-native-gain.tar.gz'
    result[gain_name]=gain_checks.package(BASE/'sensor-gain')
    onnx_result=closing_checks.export(BASE)
    onnx_name='embedded-camera/sharpstep-camera-onnx.tar.gz'
    result[onnx_name]=dict(sha256=onnx_result['archive_sha256'],bytes=(BASE/onnx_name).stat().st_size,
                           numeric_frames=onnx_result['frames'],cpu_backends=onnx_result['backends'])
    unknown=sorted(str(p.relative_to(BASE)) for p in BASE.rglob('*.tar.gz') if str(p.relative_to(BASE)) not in result)
    if unknown:raise BlockingIOError('new archives require provenance/packing check: '+str(unknown))
    return result

def cohorts():
    names={'twist-forecast':48,'twist-transfer':36,'command-to-landmark/independent':36,
           'pointing-model/optimized':72,'causal-frame-fusion/independent':45,'restoration-confirm':90,'fast-confirm':60,
           'fiducial-reading/native':30,'cfa-independent':30,'mosaic-fusion/confirm':45,
           'fiducial-reading/cfa/native-resolution/independent':30}
    sets={};counts={}
    for name,n in names.items():
        root=BASE/name;d=read(root/'design.json');cases=d.get('families',d['clips'])
        seeds={(u['seed'],u['scene_seed']) for u in d['clips']};require(len(seeds)==len(cases)==n,name)
        sets[name]=seeds;counts[name]=dict(independent_assignments=n,arms_registered=len(d['clips']))
        if (root/'outcomes').is_dir():
            o={p.stem:read(p) for p in (root/'outcomes').glob('*.json')}
            ids={r['clip_id'] for r in d['clips']}
            require(set(o)==ids,name+' outcomes');counts[name]['status']=dict(Counter(v['status'] for v in o.values()))
        if name=='pointing-model/optimized':
            closed={tuple(p.relative_to(root/'runs').parts[:2]) for p in (root/'runs').glob('*/*/metrics.json')}
            expected=set(itertools.product([u['clip_id'] for u in d['clips']],['gyro_visual','learn_gyro','learn_visual']))
            require(closed==expected,'missing closed loop');counts[name]['actual_closed_loops']=len(closed)
        if name in ('twist-transfer','command-to-landmark/independent'):
            registered={r['clip_id'] for r in d['clips']}
            require(registered=={p.name for p in (root/'physical').iterdir() if p.is_dir()},name+' interventions')
    shared=[[a,b,len(sets[a]&sets[b])] for a,b in itertools.combinations(sets,2) if sets[a]&sets[b]]
    require(not shared,'unexpected seed+scene identity between nominally distinct series: '+str(shared))
    require(read(BASE/'twist-transfer/results.json')['verified_cancelled']==36,'twist execution labels')
    return dict(separately_assigned=counts,exact_seed_scene_pairs_shared=shared,
         reused={'moving-scene':'first 15 of cfa-independent', 'mosaic learned and endpoint':'same mosaic-fusion/confirm 45; endpoint 12 of these',
                 'cfa camera transfer':'same eight GrandTour missions as camera-domain-training; new frames', 'stereo and earlier inventory':'see overlap.json'})

def cfa():
    root=BASE/'cfa-independent';published=read(root/'optics-results.json');chosen=read(BASE/'cfa-restoration/selection.json')['compact']
    worlds=[u['clip_id'] for u in read(root/'design.json')['clips']];stats={l:defaultdict(list) for l in LEVELS}
    heads=0;dense=bm=0
    for i,k in enumerate(worlds):
        starts=read(root/'images'/k/'complete.json')['windows'];require(starts==published['windows'][k],k)
        require(starts==[38,98],f'CFA missing window {k}')
        by={l:defaultdict(list) for l in LEVELS}
        for st in starts:
            name=f'{k}/{st}.json'
            arms=read(root/'scores/small'/name)['results'];classic=read(root/'scores/classical'/name)['results']
            if i<15:read(root/'scores/bm'/name);bm+=1
            if not i%3:read(root/'scores/dense'/name);dense+=1
            for l in LEVELS:
                for n,a in {**classic[l],chosen:arms[l][chosen]}.items():
                    by[l][n].append([a['rgb']['db'][0],a['tracks']['standard']['all']['epe'],a['tracks']['gaussian']['all']['epe']])
            heads+=1
        for l in LEVELS:
            for n,v in by[l].items():stats[l][n].append(np.mean(v,0))
    result={}
    for l,a in stats.items():
        a={n:np.array(v) for n,v in a.items()};reported=published['results'][l]['comparisons']['selected_vs_all_standard_classical']
        comps=[n for n in a if n!=chosen];di={n:(a[chosen]-a[n])*[1,-1,-1] for n in comps}
        expected=np.min([v.mean(0) for v in di.values()],0);near(expected,np.array(reported['mean'])[[0,4,6]],l)
        reference=min(di,key=lambda n:di[n][:,0].mean());v=di[reference][:,0]
        require(reported['wins']==int((v>0).sum()),f'{l} mechanism')
        result[l]=dict(best_full_rgb=reference,delta_db=expected[0],wins=int((v>0).sum()),standard_epe_gain=expected[1],gaussian_epe_gain=expected[2])
    return dict(worlds=len(worlds),windows=heads,bm_windows=bm,dense_windows=dense,contrasts=result)

def fusion():
    root=BASE/'mosaic-fusion';confirm=root/'confirm';learned=root/'learned'
    reports=read(confirm/'results.json');netreport=read(learned/'confirm-results.json');frozen=read(learned/'FROZEN.json')
    sentinel=read(confirm/'open-test.json')
    require(sha(learned/'FROZEN.json')==sentinel['neural_frozen_sha256'] and sha(root/'selection.json')==sentinel['classical_selection_sha256'],'freeze mismatch')
    for rel,h in frozen['models'].items():require(sha(BASE/rel)==h,rel)
    worlds=read(confirm/'design.json')['clips'];values={l:defaultdict(list) for l in LEVELS};votes=0
    for w in worlds:
        k=w['clip_id'];per={l:defaultdict(list) for l in LEVELS}
        for st in [38,98]:
            q=route_record(confirm/'scores'/k/f'{st}.json',k,st);r=read(learned/'confirm-scores'/k/f'{st}.json')
            extra=read(learned/'additional/new-after-capture'/k/f'{st}.json')
            for l in LEVELS:
                a=q[l];n=r['results'][l];require(set(extra['results'][l])=={'detail_planes','base_refit'},k)
                near(n['base']['rgb']['db'],a['base']['rgb']['db'],'common projected RGB',.001)
                for label in ('raw','rgb'):
                    require(len(n[label]['frame_psnr'])==12 and n[label]['N']==12*384*216*3,k)
                for x,y in [('gyro_raw','base'),('gyro_raw','dis_same_as_gyro'),('gyro_raw','gyro_interpolated_same_alpha')]:
                    per[l][x+'/'+y].append(a[x]['rgb']['db'][0]-a[y]['rgb']['db'][0])
                per[l]['track'].append(a['base']['tracks']['gaussian']['all']['epe']-a['gyro_raw']['tracks']['gaussian']['all']['epe'])
                per[l]['rgb/raw'].append(n['rgb']['rgb']['db'][0]-n['raw']['rgb']['db'][0])
            votes+=1
        for l in LEVELS:
            for k,v in per[l].items():values[l][k].append(np.mean(v))
    out={}
    for l,t in values.items():
        out[l]={k:float(np.mean(v)) for k,v in t.items()}
        for name,val in out[l].items():
            if name=='track':target=reports['metrics'][l]['gains']['gyro_raw_vs_base']['gaussian_epe']['mean']
            elif name=='rgb/raw':target=-netreport[l]['contrasts']['raw vs rgb']['db'][0]
            else:target=reports['metrics'][l]['gains'][name.replace('/','_vs_')]['rgb']['mean']
            near(val,target,l+' '+name)
            if name in ('track','gyro_raw/base'):
                metric='gaussian_epe' if name=='track' else 'rgb'
                published=reports['metrics'][l]['gains']['gyro_raw_vs_base'][metric]
                draws=np.random.default_rng(18021).multinomial(len(worlds),[1/len(worlds)]*len(worlds),12000)/len(worlds)
                near(np.quantile(draws@np.asarray(t[name]),[.025,.975]),published['ci'],name+' interval')
    require(votes==reports['windows']==90 and len(worlds)==reports['routes']==45,'mosaic coverage')
    return dict(worlds=45,windows=votes,shared_linear_and_learned_inputs=True,contrasts=out)

def moving():
    root=BASE/'moving-scene';design=read(BASE/'cfa-independent/design.json')['clips'][:15]
    summary=read(root/'results.json');model=read(root/'motion-models/results.json');result={}
    for l in LEVELS:
        group=defaultdict(list)
        for w in design:
            k=w['clip_id'];parts=[route_record(root/'scores'/k/f'{s}.json',k,s)['1']['methods'][l] for s in [38,98]]
            other=[route_record(root/'motion-models/scores'/k/f'{s}.json',k,s)['1'][l] for s in [38,98]]
            def db(samples,arm,reg,wrap):
                err=np.sum([(p[arm]['regions'] if wrap else p[arm])[reg] for p in samples],axis=0)
                return float(10*np.log10(255**2*err[1]/err[0])) if err[1] else np.nan
            for reg in ('full','moving_object','newly_visible'):
                group['linear/'+reg].append(db(parts,'mosaic',reg,True)-db(parts,'base',reg,True))
                for arm in ('scene','rigid'):
                    group[arm+'/'+reg].append(db(other,arm,reg,False)-db(parts,'mosaic',reg,True))
        v={k:float(np.nanmean(a)) for k,a in group.items()}
        for name,val in v.items():
            kind,reg=name.split('/')
            want=(summary['results'][l]['moving']['gains']['mosaic_vs_base'][reg] if kind=='linear' else
                  model['metrics'][l]['moving']['gains'][kind+'_vs_gyro'][reg])['mean']
            near(val,want,name)
        result[l]=v
    require(summary['routes']==model['routes']==15 and summary['windows']==model['windows']==30,'moving cohort')
    return dict(reused_native_worlds=15,windows=30,new_native_worlds=0,optical_geometry_pairs=True,contrasts=result)

def camera_originals(dataset=None,start=None,seed=931145):
    import cv2
    cv2.setNumThreads(1)
    root=BASE/'cfa-camera-transfer';d=read(root/'design.json');mission_ids=sorted(set(d['folds']['train'])|set(d['folds']['holdout']))
    early=d['test'][0] if start is None else start
    dataset=root/'data/test' if dataset is None else dataset
    cache=RUNS.parent/'cache/grandtour-exposure';num=0
    proof={}
    for serial,mission in enumerate(mission_ids):
        src=cache/mission
        with tarfile.open(src/'hdr_front.tar') as arc:
            meta=json.load(arc.extractfile('hdr_front/.zattrs'))['camera_info']
        K=np.asarray(meta['K'],float).reshape(3,3);K[:2]/=4;K[:2,2]-=.375
        x,y=cv2.fisheye.initUndistortRectifyMap(K,np.array(meta['D']),np.eye(3),K,(480,320),cv2.CV_32FC1)
        x,y=x[52:268,48:432],y[52:268,48:432];signals=[];dig=hashlib.sha256()
        with tarfile.open(src/'hdr_frames.tar') as arch:
            for j in range(early,early+12):
                blob=arch.extractfile(f'hdr_front/{j:06d}.jpeg').read();dig.update(blob)
                im=cv2.imdecode(np.frombuffer(blob,'u1'),cv2.IMREAD_COLOR)[:,:,::-1].astype('f4')/255.
                lin=np.where(im<=.04045,im/12.92,((im+.055)/1.055)**2.4)
                signals.append(cv2.remap(cv2.resize(lin,(480,320),interpolation=cv2.INTER_AREA),x,y,cv2.INTER_LINEAR))
        sig=np.stack(signals).clip(0,1);site=np.empty(sig.shape[:-1],dtype=sig.dtype)
        for a,b,ch in [(0,0,0),(0,1,1),(1,0,1),(1,1,2)]:site[:,a::2,b::2]=sig[:,a::2,b::2,ch]
        with np.load(dataset/mission/f'{early}.npz') as z:
            require(np.array_equal(z['sharp'],np.rint(sig*255).clip(0,255).astype('u1')),'JPEG target '+mission)
            require(np.max(np.abs(np.diff(z['centers'])-.1))<.002,'camera interval')
            near(z['ids'],np.arange(early,early+12),mission+' ids')
            for l,ms in [(50,20),(200,12),(1000,8)]:
                rng=np.random.default_rng(np.random.SeedSequence([seed,serial,early,l]).spawn(3)[0]);dose=l*ms/8
                noisy=(rng.poisson(site*dose)+rng.normal(0.,3.,site.shape))/dose
                codes=np.rint(128+3840*noisy).clip(0,4095).astype('u2')
                require(np.array_equal(z[f'raw_{l}'],codes),'synthetic noise '+mission);num+=codes.size
        proof[mission]=dig.hexdigest()
    return dict(real_jpeg_frames=12*len(mission_ids),recreated_simulated_raw_sites=num,first_start=early,raw_origin='software on physical JPEG',jpeg_window_sha256=proof)

def physical_camera():
    root=BASE/'cfa-camera-transfer';d=read(root/'design.json');report=root/'results.json'
    fold=d['folds'];require(fold==read(BASE/'camera-domain-training/folds.json'),'mismatched physical mission sets')
    a,b=map(set,(fold['train'],fold['holdout']));require(len(a)==len(b)==4 and not a&b,'physical folds')
    slots=lambda starts:{n for i in starts for n in range(i,i+12)}
    require(not slots(d['test'])&(slots(d['train'])|slots(d['previous_test'])),'old/new frame overlap')
    expected={(m,i) for m in a|b for i in d['test']};files=list((root/'scores').glob('*/*.json'))
    completion(report,len(expected),len(files));r=read(report)
    require(len(expected)==r['windows']==len(files)==88 and set(r['missions'])==a|b,'CFA camera count')
    values=defaultdict(lambda:defaultdict(dict))
    for mission in sorted(a|b):
        arrays=defaultdict(lambda:defaultdict(list))
        for st in d['test']:
            row=read(root/'scores'/mission/f'{st}.json')
            require(row['mission']==mission and row['start']==st and mission not in fold[row['trained']],mission)
            require((root/'data/test'/mission/f'{st}.npz').exists(),mission)
            for l in LEVELS:
                for arm,o in row['results'][l].items():
                    arrays[l][arm].append([o['quality']['rgb']['db'][0],o['pose']['error']])
        for l in LEVELS:
            for arm,x in arrays[l].items():values[l][arm][mission]=np.mean(x,0)
    out={}
    for l in LEVELS:
        arm={k:np.stack([v[m] for m in sorted(v)]).mean(0) for k,v in values[l].items()}
        names=[k for k in arm if k.startswith(('raw8','raw12'))]+['source','procedural','old_cam','burst_rgb']
        rgb=max(names,key=lambda k:arm[k][0]);pose=min(names,key=lambda k:arm[k][1])
        delta=[arm['camera'][0]-arm[rgb][0],arm[pose][1]-arm['camera'][1]]
        published=r['groups'][l]['camera']['all']
        known=published['mean'];near(delta,[known[0],known[2]],f'physical camera {l}')
        missions=sorted(a|b);random=np.random.default_rng(882013);draws=np.zeros((12000,8))
        for group in fold.values():
            ix=[missions.index(m) for m in sorted(group)]
            draws[:,ix]=random.multinomial(4,[.25]*4,12000)/8
        all_diff=np.array([[(values[l]['camera'][m]-values[l][n][m])*[1,-1] for n in names] for m in missions])
        boot=np.einsum('ws,sam->wam',draws,all_diff,optimize=True).min(1)
        ci=np.quantile(boot,[.025,.975],axis=0).T
        near(ci,np.array(published['ci'])[[0,2]],'eight-mission strongest-rival CI')
        out[l]=dict(best_full_rgb=rgb,delta_db=delta[0],ci_db=ci[0].tolist(),best_pose=pose,pose_gain_deg=delta[1],ci_deg=ci[1].tolist())
    physical=read(BASE/'physical-twist-forecast/design.json')['grandtour']
    return dict(missions=8,folds=2,windows=88,previous_train_test_frame_overlap=0,
                overlapping_anymal_kinematic_sites=len((a|b)&set(sum([physical[k] for k in ('train','validation','holdout')],[]))),
                source='real JPEG and motion, additional simulated photons and RGGB; target pre-existing JPEG',contrasts=out)

def endpoint():
    root=BASE/'mosaic-fusion/endpoint';report=root/'strict-report.json'
    ids=[f'{i:04d}' for i in range(1,46,4)];expected=set(itertools.product(ids,[38,98],[50,1000],[2,14],['mhc','base','full','dual']))
    files=list((root/'strict').glob('*/*.json'));completion(report,len(expected),len(files))
    p=read(report);group=defaultdict(list);found=set();frames=motors=0;shared={}
    for path in files:
        r=read(path);k,st,l,ms,adc,mode=r['job'];job=(k,st,l,adc,mode)
        require(job in expected and job not in found,str(path));found.add(job)
        f=r['frames'];require([v['i'] for v in f]==list(range(12)),str(path))
        names=k,st,l,adc
        for a in r['motor']:
            require(len(a['joints'])==12 and np.isfinite(a['joints']).all() and a['recv']>=a['wrote'],str(path))
            require(a['feature_recv'] is None or a['feature_recv']<=a['nominal'],'actuator used future feature')
        for v in f:
            if v['first_motor'] is not None:
                near(v['age'],(v['first_motor']-v['output_epoch'])/1e6,'frame clock',1e-5)
                require(any(t['recv']==v['first_motor'] and t['fid']==v['i'] for t in r['motor']),'missing receipt of frame ID')
            else:require(v['age'] is None,'unreceived frame has finite age')
        shared[names,mode]=[(v['i'],v['slot'],v['raw_crc'],v['crc'],v['xy'],v['ok']) for v in r['logs']]
        group[l,adc,mode].extend(f);frames+=len(f);motors+=len(r['motor'])
    require(found==expected and p['confirmed_cases']==384 and p['images']==frames==4608 and p['motor_received']==motors,'incomplete endpoint')
    for k,st,l,adc in itertools.product(ids,[38,98],[50,1000],[2,14]):
        names=k,st,l,adc
        for mode,slot in [('base',0),('full',1)]:
            main=[(i,raw,c,xy,ok) for i,s,raw,c,xy,ok in shared[names,mode]]
            dual=[(i,raw,c,xy,ok) for i,s,raw,c,xy,ok in shared[names,'dual'] if s==slot]
            require(main==dual,'independent/dual RGB or tracker mismatch')
    sections={}
    for row in p['groups']:
        key=row['light'],row['readout'],row['mode'];rows=group[key]
        fresh=np.mean([v['fresh'] for v in rows]);near(row['fresh'],fresh,'fresh')
        ages=sorted(v['age'] if v['age'] is not None else np.inf for v in rows)
        q=ages[int(np.ceil(len(ages)*.95))-1]
        if np.isfinite(q):near(row['age_p95'],q,'unconditional p95')
        else:require(row['age_p95'] is None,'missing frame excluded from p95')
        sections['/'.join(map(str,key))]=dict(fresh=float(fresh),unconditional_p95=None if not np.isfinite(q) else q)
    return dict(worlds=12,source='subset of the 45 mosaic worlds; locally received 12D packets; original dynamics replayed',
                cases=len(files),frames=frames,joint_packets=motors,sections=sections)

def inventory():
    root=BASE/'fiducial-reading/cfa/native-resolution/independent'
    design=read(root/'design.json')['clips'];worlds=[s['clip_id'] for s in design];r=read(root/'results.json')
    s=read(root/'audit.json');require(len(worlds)==r['assigned']==30 and r['outcomes']=={'complete':30},'inventory assignments')
    require(s['acquired_slots']==240 and s['identical_optical_control_frame_reports']==960,'inventory controls')
    phases=[('receipts','completed.json',1920),('multi-receipts','multi-completed.json',1440)];sums={}
    for folder,done,n in phases:
        sid=read(root/done)['session'];records=read(root/folder/(sid+'-events.json'))['records']
        count=added=0;vals=defaultdict(lambda:np.zeros(2,dtype=int))
        for x in records:
            gt=read(root/'images'/x['clip']/'truth.json')
            for g,e in zip(gt,x['events'],strict=True):
                count+=1;added+=len(e['ack']['ids']);truth=[t for t in g if t['eligible'] and t['side_px']<35]
                pair=vals[x['light'],x['mode']];pair[1]+=len(truth)
                require(len({o['id'] for o in e['outputs']})==len(e['outputs']),'duplicate object')
                if e['timely']:
                    require(e['ack']['status']=='applied' and e['ack']['committed_ns']<=e['scheduled']+int(1e9/30),'late object credited')
                    ids={o['id']:o['corners'] for o in e['outputs']}
                    for t in truth:
                        if t['id'] in ids and np.linalg.norm(np.array(ids[t['id']])-t['corner'],axis=1).mean()<=2:pair[0]+=1
        require(count==n and added==len((root/folder/(sid+'.jsonl')).read_text().splitlines()),folder)
        saved=r['levels'] if folder=='receipts' else read(root/'multi-results.json')
        for (l,m),(num,den) in vals.items():
            ref=saved[str(l)]['methods'][m]['live'];require([num,den]==[ref['small_hits'],ref['small_eligible']],folder+m)
        sums[folder]=dict(streams=len(records),reports=count,actions=added,small={'/'.join(map(str,k)):v.tolist() for k,v in vals.items()})
    return dict(worlds=30,primary_pass=r['levels']['200']['joint_pass'],runtime_reproduced=read(root.parent/'runtime-check.json'),recorded=sums)

def five_frame_followup():
    root=BASE/'cfa-independent';report=root/'results.json'
    fixed=BASE/'cfa-restoration/five-inference/scores/fresh'
    counts=dict(native_full=len(list((root/'scores/five').glob('*/*.json'))),
                calibrated_native=len(list(fixed.glob('*/*.json'))))
    donor=read(BASE/'five-frame-benchmark/calibration/results-fresh.json')
    require(donor['routes']==30 and donor['windows']==60,'five-frame RGB cohort')
    if not report.is_file():return dict(status='pending',simulated_three_color_reference_complete=True,expected_windows_per_arm=60,computed_windows=counts)
    r=read(report)
    for k in ('five','five_fixed','ideal_five_causal','ideal_five_centered'):require(r['counts'][k]==60,k)
    values={}
    for l in LEVELS:
        ref=r['results'][l]['comparisons']['selected_vs_corrected_five']
        direct=[]
        for k,starts in r['windows'].items():
            ds=[]
            for st in starts:
                n=read(root/'scores/small'/k/f'{st}.json')['results'][l]['cfa']['rgb']['db'][0]
                b=read(fixed/k/f'{st}.json')['results'][l]['five_fixed']['rgb']['db'][0]
                ds.append(n-b)
            direct.append(np.mean(ds))
        near(np.mean(direct),ref['mean'][0],'corrected five '+l)
        values[l]=float(np.mean(direct))
    return dict(status='verified',windows_per_arm=60,compact_minus_corrected_five_full_db=values)

def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--require-complete',action='store_true',help='Return 2 if a core section has pending records.')
    parser.add_argument('--require-followups',action='store_true',help='Require additional Bayer five-frame, calibrated-camera, repaired BM and execution-observer comparisons.')
    parser.add_argument('--output',type=Path,default=HERE/'campaign-verification.json')
    args=parser.parse_args();rows={}
    for key,fn in [('original_ledger',legacy),('independent_cohorts',cohorts),('sender_packages',packages),('cfa_30',cfa),
                   ('fusion_45',fusion),('moving_scene',moving),('source_camera_jpegs',camera_originals),('camera_transfer',physical_camera),('strict_endpoint',endpoint),
                   ('inventory_host',inventory),('physical_command_observer',lambda:extended.physical_command_observer(BASE)),('additional_host_consumers',lambda:extended.functional_delivery(BASE)),('local_links',links)]:
        try:rows[key]=dict(status='verified',checks=fn())
        except BlockingIOError as e:rows[key]=dict(status='pending',reason=str(e))
        except Exception as e:rows[key]=dict(status='failed',reason=f'{type(e).__name__}: {e}')
        print(f'{key}: {rows[key]["status"]} {rows[key].get("reason","")}',flush=True)
    more={}
    for name,fn in [('full_five_frame_bayer',five_frame_followup),('corrected_classical_15',lambda:extended.corrected_bm_simulated(BASE)),
                    ('camera_full_competitors',lambda:extended.camera_competition(BASE)),('new_simulated_execution_observer',lambda:extended.simulated_command_observer(BASE)),
                    ('archived_cfa_five',lambda:closing_checks.five_archive(BASE)),('wheeled_motor_control',lambda:closing_checks.motor(BASE)),
                    ('measured_noise_contract',lambda:closing_checks.camera_noise(BASE)),('within_between_frame_geometry',lambda:closing_checks.raw_geometry(BASE)),
                    ('actuator_scaling',lambda:closing_checks.actuator(BASE)),
                    ('physical_continuous_odometry',lambda:closing_checks.navigation(BASE)),('analog_gain',lambda:gain_checks.verify(BASE)),
                    ('onnx_camera',lambda:closing_checks.export(BASE)),('causal_camera_students',lambda:camera_student_checks.verify(BASE,camera_originals)),
                    ('camera_student_cpu_budgets',lambda:camera_student_checks.execution(BASE/'cfa-camera-transfer/anchored-student')),
                    ('camera_sustained_raw_and_joint_receiver',lambda:camera_student_checks.camera_rate30(BASE)),
                    ('camera_progressive_joint_receiver',lambda:camera_student_checks.progressive(BASE))]:
        try:more[name]=fn()
        except Exception as e:more[name]=dict(status='failed',reason=f'{type(e).__name__}: {e}')
        print(name,more[name]['status'],more[name].get('reason',''),flush=True)
    summary=dict(utc=datetime.now(timezone.utc).isoformat(),checks=rows,additional_followups=more)
    tmp=args.output.with_suffix('.tmp');tmp.write_text(json.dumps(summary,indent=2,allow_nan=False)+'\n');tmp.replace(args.output)
    if any(v['status']=='failed' for v in [*rows.values(),*more.values()]):return 1
    if (args.require_complete or args.require_followups) and any(v['status']=='pending' for v in rows.values()):return 2
    return 2 if args.require_followups and any(v['status']=='pending' for v in more.values()) else 0

if __name__=='__main__':raise SystemExit(main())
