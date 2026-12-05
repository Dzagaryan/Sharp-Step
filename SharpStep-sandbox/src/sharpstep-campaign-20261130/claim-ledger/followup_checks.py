"""Independent follow-ups to the original registered campaign acceptance."""
from collections import defaultdict
from pathlib import Path, PurePosixPath
import ast
import csv
import hashlib
import json
import tarfile
import numpy as np

def load(path): return json.loads(path.read_text())
def check(value,message):
    if not value: raise ValueError(message)
def digest(data): return hashlib.sha256(data).hexdigest()

def recent_packages(base):
    result={}
    for rel,kind in [('mosaic-fusion/tiny-isp/tiny-rggb12-source.tar.gz','tiny'),('mosaic-fusion/learned/runtime/sharpstep-registered-rgb.tar.gz','registered')]:
        p=base/rel;root=p.parent
        if not p.is_file():raise BlockingIOError(str(p))
        sha=digest(p.read_bytes())
        check((root/('package.sha256' if kind=='tiny' else 'bundle.sha256')).read_text().split()[0]==sha,'recent archive hash '+rel)
        files={}
        with tarfile.open(p) as archive:
            for info in archive:
                n=PurePosixPath(info.name)
                check(info.isfile() and '..' not in n.parts and not n.is_absolute(),'unsafe archive path '+info.name)
                if kind=='tiny':check(n.parts[0]=='tiny_isp','tiny prefix');n=n.relative_to('tiny_isp')
                check(str(n) not in files,'duplicate '+str(n))
                files[str(n)]=archive.extractfile(info).read()
        sums={n:h for h,n in (s.split('  ',1) for s in files['SHA256SUMS'].decode().splitlines())}
        check(set(sums)==set(files)-{'SHA256SUMS'} and all(digest(files[n])==h for n,h in sums.items()),'inner manifest '+rel)
        if kind=='tiny':
            check(all(files[n]==(root/n).read_bytes() for n in sums),'tiny source')
            q=load(root/'package-check.json')
            check(q['output_values_checked']==8*216*384*3 and q['short_packet_rejections']==8 and len(q['matching_outputs'])==8,'tiny runtime')
            record='package-check.json'
        else:
            learn=root.parent;fuse=learn.parent
            for n in sums:
                if n in ('engine.py','components.py'):continue
                if n.startswith('raw_camera/'):src=base/'cfa-restoration'/n
                elif n.startswith('weights/'):src=learn/'models'/Path(n).name
                elif n in ('camera.py','publish.py','kernels.cpp'):src=fuse/'runtime'/n
                elif n=='FROZEN.json':src=learn/n
                else:src=root/n
                check(src.read_bytes()==files[n],n)
            def defs(data):
                return {n.name:ast.dump(n,include_attributes=False) for n in ast.parse(data).body if isinstance(n,(ast.ClassDef,ast.FunctionDef))}
            ext=defs(files['engine.py']);src=defs((root/'engine.py').read_text().replace("LEARN/'models'","HERE/'weights'"))
            check(ext==src,'registered packaged engine')
            frags={}
            for source,chosen,changes in [(learn/'scorer.py',['Residual'],[]),(fuse/'fuse.py',['warp','inside','visual'],[('def estimate(','def visual(')]),
                (base/'temporal-restoration/filters.py',['normalized'],[]),(base/'task-aware-restoration/preserve_photon_luminance.py',['restore_color','preserve_photon_luminance'],[]),
                (learn/'fast_simple.py',['Detail'],[("FILT['normalized']",'normalized'),('ev.previous.restore_color(','restore_color(')])]:
                text=source.read_text()
                for old,new in changes:text=text.replace(old,new)
                src=defs(text);frags.update({k:src[k] for k in chosen})
            check(defs(files['components.py'])==frags,'registered packaged component definitions')
            q=load(root/'bundle-check.json')
            check(set(q)=={'rgb','base_refit','detail_planes','base'} and all(v['n']==12*384*216*3 and v['max']<=1 and v['different']/v['n']<=.001 for v in q.values()),'registered bundle fidelity')
            record='bundle-check.json'
        result[rel]=dict(bytes=p.stat().st_size,sha256=sha,files=len(files),source_or_manifest_files=len(sums),execution_record=record)
    return result

def functional_delivery(base):
    root=base/'mosaic-fusion/learned/runtime'
    checked={}
    for tag in ('3p','4p','6e','6emt','4prep'):
        frozen=load(root/'verification.json')[tag]
        with_tables=load(root/f'outcomes-{tag}.json')
        arms=('rgb','base_refit') if tag=='4prep' else ('rgb','base_refit','base','detail_planes')
        for arm in arms:
            rows=[row for p in (root/'clocks').glob(f'val-{arm}-{tag}-b*.csv') for row in csv.DictReader(p.open())]
            ids={(r['key'],int(r['start']),int(r['l']),int(r['j'])) for r in rows}
            check(len(rows)==len(ids)==1080 and {k for k,s,l,j in ids}=={f'{i:04d}' for i in range(31,46)},'registered runtime assignment '+tag+arm)
            count=sum(float(r['final_ms'])<=100/3 for r in rows)
            check(count==frozen['frames_in_time'][arm],'registered hardware-clock count '+tag+arm)
        d=with_tables['contrasts']['50']['33-rgb-vs-base_refit']['epe'][:3]
        check(np.allclose(d,frozen['dark_functional_epe_ci']),'registered EPE CI '+tag)
        checked[tag]=dict(in_time_rgb=frozen['frames_in_time']['rgb'],n=1080,dark_epe=list(d))
    tiny=base/'mosaic-fusion/tiny-isp'
    r=load(tiny/'test-results.json')
    archives=sorted((tiny/'outcomes').glob('*/*.json'))
    grouped=defaultdict(list);n=motor=changed=0
    for p in archives:
        a=load(p)
        key,start,l,ms,adc,method=a['job']
        check(adc==2 and len(a['stamps'])==len(a['frames'])==12,'tiny acquisition '+str(p))
        grouped[(key,start,l)].append((method,tuple(a['point']),tuple(t['crc'] for t in a['stamps'])))
        n+=len(a['frames']);motor+=len(a['motor']);changed+=sum(t['delta_native_rms_rad']>1e-6 for t in a['motor'])
        check(all(t['feature_recv'] is None or t['feature_recv']<=t['nominal'] for t in a['motor']),'tiny fallback clock')
    for key,group in grouped.items():
        check(len(group)==4 and len({m for m,_,_ in group})==4 and len({(p,c) for _,p,c in group})==1,'tiny same RAW/point '+str(key))
    check(len(archives)==r['assignments']==528 and n==r['images'] and motor==r['motor'] and changed==r['changed_motor'],'tiny clock/12D total')
    return dict(registered_rgb=checked,tiny_isp=dict(assignments=len(archives),images=n,motor=motor,changed_motor=changed,paired_windows=len(grouped)))

def corrected_bm_simulated(base):
    root=base/'cfa-camera-transfer/competitors/simulated'
    n=len(list((root/'test').glob('*/*.json')))
    if not (root/'results.json').is_file():return dict(status='pending',windows_computed=n,expected=30)
    r=load(root/'results.json');src=base/'cfa-independent'
    worlds=[v['clip_id'] for v in load(src/'design.json')['clips'][:15]]
    check(r['worlds']==worlds and n==r['windows']==30,'design restricted to first registered 15 BM worlds')
    out={}
    for l in ['50','200','1000']:
        by=defaultdict(list)
        for k in worlds:
            item=defaultdict(list)
            for s in load(src/'images'/k/'complete.json')['windows']:
                for cat,p in [('new',root/'test'/k/f'{s}.json')]+[(a,src/'scores'/a/k/f'{s}.json') for a in ('classical','bm','small')]:
                    for tag,v in load(p)['results'][l].items():
                        if cat!='small' or tag=='cfa':item[tag].append(v['rgb']['db'][0])
            for tag,v in item.items():by[tag].append(np.mean(v))
        sums={k:float(np.mean(v)) for k,v in by.items()}
        best=max((k for k in sums if k!='cfa'),key=sums.get)
        gain=sums['cfa']-sums[best]
        check(best==r['groups'][l]['best_by_metric'][0] and np.isclose(gain,r['groups'][l]['mean'][0],rtol=0,atol=1e-10),'corrected BM simulation '+l)
        out[l]=dict(best=best,compact_delta_db=gain,wins=int(np.sum(np.array(by['cfa'])>by[best])))
    return dict(status='verified',worlds=15,windows=n,results=out)

def camera_competition(base):
    original=base/'cfa-camera-transfer';root=original/'competitors'
    partial={k:len(list((root/'scores'/k).glob('*/*.json'))) for k in ('bm','five')}
    if not (root/'results.json').is_file() or len(list((root/'timing').glob('*.json')))<4:
        return dict(status='pending',windows_computed=partial,expected=88,speed_records=len(list((root/'timing').glob('*.json'))))
    r=load(root/'results.json');d=load(original/'design.json');bm=load(root/'bm-frozen.json')
    missions=sorted(set(d['folds']['train'])|set(d['folds']['holdout']))
    check(r['missions']==missions and r['windows']==88 and set(partial.values())=={88},'camera 88 complete')
    for f,ms in d['folds'].items():
        a=load(root/'weights'/f/'frozen.json');o=load(original/'weights'/f/'frozen.json')
        dh=hashlib.sha256();rng=np.random.default_rng(864721)
        for _ in range(1600*18):dh.update(np.asarray((rng.integers(4),rng.integers(4320)),dtype='<i4').tobytes())
        check(a['train']==sorted(ms) and a['indices']==o['selection']==dh.hexdigest() and a['steps']*a['batch']==28800,'camera matched sampler')
        check(a['params']==2479096 and a['weights']==digest((root/'weights'/f/'y.pt').read_bytes()) and a['initial']==digest((base/'cfa-restoration/weights/five/step-4000.pt').read_bytes()),'camera five provenance')
        for l in ('50','200','1000'):
            for t in ('direct','four'):
                selection=bm[f][l];vals=selection['development']
                chosen=sorted((k for k in vals if k.endswith(t)),key=lambda k:(-vals[k],k))[0]
                check(chosen==selection[t],'BM TRAIN selector '+f+l+t)
    grouped={l:defaultdict(list) for l in ['50','200','1000']}
    for m in missions:
        fold=next(f for f,test in d['folds'].items() if m not in test);by={l:defaultdict(list) for l in grouped}
        for s in d['test']:
            files=[original/'scores'/m/f'{s}.json']+[(root/'scores'/tag/m/f'{s}.json') for tag in ('bm','five')]
            h=hashlib.sha256()
            with (original/'data/test'/m/f'{s}.npz').open('rb') as f:h=hashlib.file_digest(f,'sha256')
            for i,p in enumerate(files):
                rec=load(p)
                check((rec['mission'],rec['start'],rec['trained'])==(m,s,fold),'camera grouping')
                if i:check(rec['sensor']==h.hexdigest(),'same RAW bytes')
                for l,g in rec['results'].items():
                    for tag,v in g.items():
                        if tag=='n2n':continue
                        by[l][tag].append([v['quality']['rgb']['db'][0],v['pose']['error']])
        for l in grouped:
            for tag,q in by[l].items():grouped[l][tag].append(np.mean(q,0))
    out={}
    for l,arms in grouped.items():
        means={k:np.mean(v,0) for k,v in arms.items()}
        full=max((k for k in means if k!='camera'),key=lambda k:means[k][0])
        angle=min((k for k in means if k!='camera'),key=lambda k:means[k][1])
        q=r['groups'][l]['contrasts']['all']
        for k,col,ix,sgn in [(full,0,0,1),(angle,1,2,-1)]:
            check(k==q['best_by_metric'][ix] and np.isclose((means['camera'][col]-means[k][col])*sgn,q['mean'][ix],rtol=0,atol=1e-9),'camera paired aggregate '+l+k)
        out[l]=dict(strongest_rgb=full,delta_db=q['mean'][0],strongest_angle=angle,angle_reduction_deg=q['mean'][2],wins=q['wins'])
    timing={}
    for arm in ['compact','direct','four','five']:
        t=load(root/'timing'/f'{arm}.json')
        check(all(len(x)==12 for x in t['records'].values()) and len(t['records'])==6,'six timing windows '+arm)
        for l in ['50','200','1000']:
            rows=[v for k,events in t['records'].items() if k.endswith('-'+l) for v in events]
            check(max(v['max_lsb'] for v in rows)<=1 and len(rows)==24,'runtime support '+arm)
            warm=np.array([v['proc_ms'] for v in rows if v['j']>0])
            check(np.allclose(np.quantile(warm,[.5,.95,.99]),t['groups'][l]['warm_full_processing_ms']),'raw-to-full latency '+arm)
        timing[arm]=t['groups']['50']['warm_full_processing_ms'][:2]
    return dict(status='verified',missions=8,windows=88,paired=out,single_core_dark_p50_p95_ms=timing)

def observer_packages(base):
    out={}
    for rel,tag in [('execution-observer/physical/physical-command-predictor.tar.gz','physical'),('execution-observer/sharpstep-execution-observer.tar.gz','simulated')]:
        p=base/rel;root=p.parent
        source=root/('verification.json' if tag=='physical' else 'portable-previous.json')
        if not source.is_file():raise BlockingIOError(str(source))
        s=load(source);crc=digest(p.read_bytes())
        check(crc==s['portable_sha' if tag=='physical' else 'sha256'],'observer archive hash')
        mem={}
        with tarfile.open(p) as arc:
            for info in arc:
                n=PurePosixPath(info.name)
                check(info.isfile() and '..' not in n.parts and not n.is_absolute(),'observer archive path')
                if tag=='simulated':
                    check(n.parts[0]=='execution_observer','observer simulated prefix');n=n.relative_to('execution_observer')
                check(str(n) not in mem,'observer duplicate')
                mem[str(n)]=arc.extractfile(info).read()
        manifest='SHA256SUMS' if tag=='physical' else 'manifest.sha256'
        sums={n:h for h,n in (s.split('  ',1) for s in mem[manifest].decode().splitlines())}
        check(set(sums)==set(mem)-{manifest} and all(digest(mem[n])==h for n,h in sums.items()),'observer inner manifest')
        work=root/('portable' if tag=='physical' else 'execution_observer')
        check(all((work/k).read_bytes()==v for k,v in mem.items() if k!=manifest),'observer working source '+tag)
        if tag=='physical':
            check(digest(mem['observer.npz'])==load(root/'FROZEN.json')['model_sha256']==digest((root/'observer.npz').read_bytes()),'physical weight source')
            check(s['missions']==14 and s['event_cutoff_combinations']==210 and s['max_pose_component_difference']<2e-7 and s['old_packet_counterfactual_verified'],'physical numerical adapter')
        else:
            check(s['posterior_and_pose']==1008 and s['families']==36 and s['future_and_order_checks']==72 and s['max_probability_abs_difference']<1e-8,'simulated numerical adapter')
        out[rel]=dict(bytes=p.stat().st_size,sha256=crc,files=len(mem),source_or_manifest_files=len(sums),execution_record=source.name)
    return out

def physical_command_observer(base):
    root=base/'execution-observer/physical';r=load(root/'results.json')
    missions=load(base/'physical-twist-forecast/design.json')['grandtour']['holdout']
    check(len(missions)==14,'physical command observer holdout')
    sums=defaultdict(list);count=0
    for m in missions:
        with np.load(root/'predictions'/f'{m}.npz') as ar:
            count+=len(ar['t'])
            for cut in [5,10,20,40,60]:
                diff=ar[f'{cut}_sensor_error']-ar[f'{cut}_current_error'];sums[cut].append(diff.mean(0))
    out={}
    for cut,vals in sums.items():
        rec=r['by_cut'][str(cut)]['all']
        check(rec['n']==count and rec['missions']==len(missions),'physical command prediction denominator')
        a=np.stack(vals);out[cut]={}
        best=rec['paired_effects']['sensor-current']
        for i,k in enumerate(r['units']):
            ref=best[k]
            check(abs(a[:,i].mean()-ref['mean'])<1e-8 and int(sum(a[:,i]>0))==ref['win'],'physical camera observer contrast')
            out[cut][k]=dict(mean=float(a[:,i].mean()),wins=int(sum(a[:,i]>0)))
    return dict(missions=14,recorded_command_events=count,by_cutoff=out,physics='STIM rotation and TSIF translation proxy; no actuator accept signal')

def simulated_command_observer(base):
    from scipy.special import expit
    from scipy.spatial.transform import Rotation
    root=base/'execution-observer';fresh=root/'confirm';design=load(fresh/'design.json')
    closed=list((fresh/'physical').glob('*/complete.json'))
    if not (fresh/'verification.json').is_file():return dict(status='pending',branches_closed=len(closed),branches_expected=192)
    shipped=root/'portable-fresh.json'
    if not shipped.is_file():return dict(status='pending',branches_closed=len(closed),reason='fresh archive runtime comparison')
    portable=load(shipped)
    check(portable['families']==48 and portable['branches']==192 and portable['future_and_order_checks']==192 and
          portable['posterior_and_pose']==2688 and portable['sha256']==digest((root/'sharpstep-execution-observer.tar.gz').read_bytes()) and
          portable['max_probability_abs_difference']<1e-8 and portable['max_pose_component_abs_difference']<1e-8,'fresh exported observer')
    names=[a['family'] for a in design['families']]
    check(len(names)==len(set(names))==48 and len(closed)==len(design['clips'])==192,'observer family assignment')
    current={(a['seed'],a['scene_seed']) for a in design['families']}
    for archive in ('twist-transfer','twist-forecast'):
        check(not current&{(a['seed'],a['scene_seed']) for a in load(base/archive/'design.json')['clips']},'fresh observer reused assigned seed')
    cfg=load(fresh/'verification.json')
    for key in cfg['reruns']:
        for rel in ('actor.npz','physics/trajectory.npz'):
            with np.load(fresh/'repeat'/key/rel) as a,np.load(fresh/'physical'/key/rel) as b:
                check(a.files==b.files and all(np.array_equal(a[k],b[k]) for k in a),'observer native rerun '+key)
    uv=np.meshgrid(np.linspace(-75,75,9),np.linspace(-41,41,7))
    rays=np.stack([np.ones(63),-uv[0].ravel()/138,-uv[1].ravel()/138],axis=1)
    def proj(x):
        mat=Rotation.from_rotvec(x[:,3:]).as_matrix()
        xyz=(rays[None]-x[:,:3,None].transpose(0,2,1))@mat
        return -138*xyz[:,:,1:]/xyz[:,:,:1]
    bank=np.load(root/'execution_observer/weights.npz')
    out={}
    for condition in cfg['conditions']:
        report=load(fresh/f'results-{condition}.json')
        check(report['families']==names,'observer grouping '+condition)
        gain=[]
        for m in names:
            vals=[]
            with np.load(fresh/'observations'/condition/f'{m}.npz') as ar:
                j=ar['offsets'].tolist().index(20)
                truth=proj(ar['truth'][:2]);delta=ar['delta']
                for obs,anchor,response in zip(ar['observation'],ar['anchor'],ar['response']):
                    sensor=obs[:2,j,:,:34].reshape(2,-1)
                    x=np.concatenate((sensor,(sensor[:,:,None]*delta[None,None,:]).reshape(2,-1)),axis=1)
                    k='20_sensors_'
                    p=expit(((x-bank[k+'mean'])/bank[k+'scale'])@bank[k+'coef']+bank[k+'bias'])
                    position=anchor[None]+p[:,None]*response[None]
                    candidate=np.linalg.norm(proj(position)-truth,axis=-1).mean()
                    baseline=np.linalg.norm(proj(np.repeat((anchor+.5*response)[None],2,axis=0))-truth,axis=-1).mean()
                    vals.append(baseline-candidate)
            gain.append(np.mean(vals))
        ref=report['results']['20']['sensors']['gain/balanced/observer_vs_prior']
        check(ref['n']==48 and abs(np.mean(gain)-ref['mean'])<1e-8,'observer physical projection difference '+condition)
        out[condition]=dict(mean=float(np.mean(gain)),wins=int(np.sum(np.asarray(gain)>0)),min=float(np.min(gain)),max=float(np.max(gain)))
    return dict(status='verified',families=48,native_branches=192,replicate_reruns=len(cfg['reruns']),by_condition=out)

def adaptive_and_pixel_packages(base):
    out={}
    for rel,tag in [('adaptive-tiny-isp/adaptive-rggb12-source.tar.gz','adaptive'),('go2-motor-pixels/go2-pixel-forecast.tar.gz','pixels')]:
        p=base/rel;root=p.parent;sha=digest(p.read_bytes());mem={}
        prefix='adaptive_isp' if tag=='adaptive' else 'portable'
        with tarfile.open(p) as arc:
            for info in arc:
                n=PurePosixPath(info.name)
                check(n.parts[0]==prefix and '..' not in n.parts and not n.is_absolute(),'adaptive/pixel prefix')
                if info.isdir():check(n==PurePosixPath(prefix),'unexpected archive directory');continue
                check(info.isfile(),'unsafe adaptive/pixel member');k=str(n.relative_to(prefix))
                check(k not in mem,'duplicate in source archive');mem[k]=arc.extractfile(info).read()
        check(all((root/'portable'/n).read_bytes()==v for n,v in mem.items()),'working bundle '+tag)
        if tag=='adaptive':
            q=load(root/'portable-check.json');frozen={n:h for h,n in (s.split('  ',1) for s in mem['SHA256SUMS'].decode().splitlines())}
            check(set(frozen)==set(mem)-{'SHA256SUMS'} and all(digest(mem[n])==h for n,h in frozen.items()),'adaptive internal manifest')
            check(sha==q['archive_sha256'] and q['values']==31352832 and q['changed_values']==0 and q['short_frame_rejections']==7,'adaptive portable')
            check(mem['old.npy']==(base/'mosaic-fusion/tiny-isp/weights/50-reg5edge.npy').read_bytes() and mem['refit.npy']==(root/'refit.npy').read_bytes(),'adaptive source weights')
            note='portable-check.json'
        else:
            q=load(root/'verification.json')
            check(digest(mem['parameters.pkl'])==q['model_sha']==load(root/'FROZEN.json')['sha'],'pixel forecast model')
            check(sha in (root/'outputs.sha256').read_text() and q['n_checks']==24 and q['covered_temporal_blocks']==12 and q['predicted_points_across_horizons']==514 and q['max_original_coordinate_diff_px480']<1e-8,'physical pixel forecast check')
            note='verification.json'
        out[rel]=dict(bytes=p.stat().st_size,sha256=sha,files=len(mem),source_or_manifest_files=len(mem),execution_record=note)
    return out

def early_pixel_package(base):
    """Match the frozen model and run the numerical receiver example from extracted bytes."""
    import os
    import subprocess
    import sys
    import tempfile
    top=base/'go2-early-pixel-ipc'
    rel='go2-early-pixel-ipc/residual/early-pixel-forecast.tar.gz'
    archive=base/rel;root=archive.parent;checksum=digest(archive.read_bytes())
    published={name:h for h,name in (r.split('  ',1) for r in (top/'outputs.sha256').read_text().splitlines())}
    check(checksum==published['residual/'+archive.name],'early forecast ship hash')
    with tempfile.TemporaryDirectory() as work,tarfile.open(archive) as tar:
        inputs={}
        for entry in tar:
            p=PurePosixPath(entry.name)
            check(p.parts[0]=='portable' and '..' not in p.parts and not p.is_absolute(),'early forecast archive prefix')
            if entry.isdir():
                check(str(p)=='portable','unexpected archive subdirectory');continue
            check(entry.isfile() and len(p.parts)==2 and p.name not in inputs,'unsafe early forecast member')
            data=tar.extractfile(entry).read()
            check(data==(root/'portable'/p.name).read_bytes(),'exported early forecast member')
            (Path(work)/p.name).write_bytes(data);inputs[p.name]=data
        cfg=json.loads(inputs['FROZEN.json'])
        check(cfg==load(root/'FROZEN.json') and digest(inputs['parameters.pkl'])==cfg['sha']==digest((root/'parameters.pkl').read_bytes()),'early forecast model provenance')
        with np.load(Path(work)/'prefix.npz') as row:
            check(all(row[k][-1]<=row['T']-.0025 for k in ('it','st','ct')),'early forecast future sensor')
        with np.load(Path(work)/'expected-sink.npz') as row:
            count=len(row['past_id']);check(count>0 and all(str(h)+'_routed' in row for h in (20,50)),'early forecast receiver outputs')
        result=subprocess.run([sys.executable,'-B',str(Path(work)/'demo.py')],cwd=work,env={**os.environ,'OPENBLAS_NUM_THREADS':'1'},
            timeout=30,capture_output=True,text=True,check=True)
        check('all outputs match the receiving process' in result.stdout,'early forecast executable')
    return {rel:dict(bytes=archive.stat().st_size,sha256=checksum,files=len(inputs),source_or_manifest_files=len(inputs),execution_record=f'extracted demo passed {count} targets, 2 horizons')}


def native_and_embedded_packages(base):
    out={}
    for folder,prefix,archive in [('embedded-camera','camera-onnx','sharpstep-camera-onnx.tar.gz'),('sensor-gain','native-gain','sharpstep-native-gain.tar.gz')]:
        root=base/folder;path=root/archive;record=load(root/'package-check.json')
        crc=digest(path.read_bytes());check(crc==record['sha256'] and record['bytes']==path.stat().st_size,'native camera package checksum')
        files={}
        with tarfile.open(path) as a:
            for entry in a:
                n=PurePosixPath(entry.name)
                check(n.parts[0]==prefix and len(n.parts)==2 and not n.is_absolute() and entry.isfile() and n.name not in files,'native camera source path')
                files[n.name]=a.extractfile(entry).read()
        expected={n:h for h,n in (s.split('  ',1) for s in files['SHA256SUMS'].decode().splitlines())}
        check(set(expected)==set(files)-{'SHA256SUMS'} and all(digest(files[n])==h for n,h in expected.items()),'native camera complete manifest')
        graph=load(base/'embedded-camera/graphs.json')
        check(graph['checkpoint_sha256']==digest((base/'cfa-camera-transfer/weights/train/y.pt').read_bytes()),'exported model original trained camera weights')
        for n in ('camera-fp16.onnx','camera-fp32.onnx','camera.py','history.py','mosaic.py'):
            check(files[n]==(base/'embedded-camera'/n).read_bytes(),'native camera exported operator '+n)
        if folder=='embedded-camera':
            for n in ('device_bench.py','fixture.npz','graphs.json'):check(files[n]==(root/n).read_bytes(),'embedded fixture '+n)
            for fp,x in record['isolated'].items():
                check(x['frames']==len(x['raw_ready_to_received_ms'])==12 and x['reference_max_lsb']<=1 and x['model_sha256']==digest(files['camera-'+fp+'.onnx']),'portable ONNX numerical execution')
            ver=load(root/'verification.json');check(ver['frames']==432 and all(ver['backends'][fp]['max_lsb']<=1 for fp in ('fp16','fp32')),'camera-domain ONNX numerical support')
        else:
            for n in ('apply_raw.py','native.py','calibrate.py'):check(files[n]==(root/n).read_bytes(),'native gain source '+n)
            profiles={k:v['measured'] for k,v in load(root/'calibrations.json').items()}
            config=json.loads(files['profiles.json'])
            if 'profiles' in config:
                check(config['selectable']==['800','2000'] and set(config['selectable'])<=set(profiles),'supported measured gain selection')
                installed=config['profiles']
            else:installed=config
            check(installed==profiles and len(profiles)==record['profiles_recomputed']==4,'four simulated calibrated gain profiles')
            check(all(v['max_lsb']<=1 and v['values']==12*216*384*3 for v in record['isolated'].values()),'native gain runtime measurements')
        out[str(path.relative_to(base))]=dict(bytes=path.stat().st_size,sha256=crc,files=len(files),source_or_manifest_files=len(expected),execution_record='package-check.json')
    return out
