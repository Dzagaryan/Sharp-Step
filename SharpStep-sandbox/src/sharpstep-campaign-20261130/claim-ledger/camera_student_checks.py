"""Recompute both camera-student decisions from individual windows and RGB receipts."""
from pathlib import Path
import hashlib
import json
import numpy as np


def read(path):
    return json.loads(path.read_text())


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def require(value, message):
    if not value:
        raise ValueError(message)


def near(a, b, message, eps=1e-8):
    require(np.allclose(a, b, rtol=0, atol=eps), message)


def delivery(path, expected):
    record = read(path)
    out = {}
    for mode, series in record['records'].items():
        events = []
        for label, sequence in series.items():
            require([v['frame'] for v in sequence] == list(range(12)), 'ordered RGB receipts '+label)
            for x in sequence:
                near(x['raw_ready_minus_due_ms'] + x['raw_ready_to_rgb_rx_ms'], x['source_due_to_rgb_rx_ms'], 'receipt clock')
                require(x['ack_after_rgb_ms'] >= 0 and x['raw_ready_to_rgb_rx_ms'] >= x['process_ms'], 'receipt precedes computation')
            events.extend(sequence)
        require(len(events) == expected, 'missing local receipts')
        warm = [v for v in events if v['frame'] > 0]
        lat = np.array([v['raw_ready_to_rgb_rx_ms'] for v in events])
        stats = record['results'][mode]
        near(np.quantile([v['raw_ready_to_rgb_rx_ms'] for v in warm],[.5,.95,.99]), stats['receipt_p50_p95_p99_ms'], 'warm packet latency')
        require(int(np.sum(lat <= 100/3)) == stats['within_33ms_from_raw'] and max(v['max_lsb'] for v in events) <= 1, 'delivered frame count or colors')
        out[mode] = dict(frames=len(events), within_budget=stats['within_33ms_from_raw'], warm_p95=stats['receipt_p50_p95_p99_ms'][1], all_p95=float(np.quantile(lat,.95)))
    # Every arm received the same ordered RAW byte payload.
    source = next(iter(record['records'].values()))
    for series in record['records'].values():
        require(set(source) == set(series), 'receipt window differs by arm')
        for label in source:
            require([r['raw_crc'] for r in series[label]] == [r['raw_crc'] for r in source[label]], 'input CRC sequence '+label)
    return out


def metrics(method):
    return np.array([method['quality']['rgb']['db'][0],method['quality']['sse'],method['pose']['error'],method['pose']['fallback'],method['pose']['valid']])


def contrast(values, base):
    diff = values[:,0]-base[:,0]
    return float(diff.mean()), float(10*np.log10(base[:,1].mean()/values[:,1].mean())), int(np.sum(diff > 0))


def development(root, design, anchor):
    dev = read(root/'development.json')
    decision = read(root/'DECISION.json')
    base_tag = 'anchor' if anchor else 'camera'
    steps = (1600,3200) if anchor else (1600,2400)
    kinds = ('current','history','distilled') if anchor else ('spatial','causal','distilled')
    names = [f'{tag}-{step}' for step in steps for tag in kinds]
    missions = sorted(set(design['folds']['train']) | set(design['folds']['holdout']))
    require(len(missions)==8 and dev['windows']==24 and dev['missions']==missions, 'student development grouping')
    identity = []
    grouped = {l:{k:[] for k in [base_tag,*names]} for l in ['50','200','1000']}
    for m in missions:
        values = {l:{k:[] for k in arms} for l,arms in grouped.items()}
        for s in (123,442,636):
            if anchor:
                row = read(root/'development'/m/f'{s}.json')
                require(m not in design['folds'][row['fold']], 'same training mission')
                identity.extend(row['identity'].values())
                results = row['results']
            else:
                results = read(root.parent/'scores'/m/f'{s}.json')['results']
                for step in steps:
                    row = read(root/'development'/str(step)/m/f'{s}.json')
                    for l,arms in row['results'].items():
                        results[l].update({f'{tag}-{step}':v for tag,v in arms.items()})
            for l,arms in values.items():
                for k,ls in arms.items():
                    ls.append(metrics(results[l][k]))
        for l,arms in values.items():
            for k,ls in arms.items():
                grouped[l][k].append(np.mean(ls,axis=0))
    for l,arms in grouped.items():
        for k in names:
            gain,pool,wins=contrast(np.asarray(arms[k]),np.asarray(arms[base_tag]))
            row=dev['groups'][l][k]
            near([gain,pool,wins],[row['mean_full_gain'],row['pooled_gain'],row['wins']],f'{root.name} {l} {k} development contrast')
    eligible = names if anchor else [k for k in names if not k.startswith('spatial')]
    def order(k):
        row=dev['groups']['50'][k]
        return (-min(row['mean_full_gain'],row['pooled_gain']),int(k.split('-')[1]),int(k.startswith('distilled')),int(k.startswith('history')))
    winner=min(eligible,key=order)
    require(winner==decision['candidate']==dev['chosen'],'development selection')
    for f in design['folds']:
        kind, step=winner.split('-')
        require(decision['weights'][f]==sha(root/'weights'/f/f'{step}-{kind}.pt'),'selected checkpoint')
    require(decision['selection']==sha(root/'development.json') and decision['clocks']==sha(root/'endpoint.json'),'selection and timing hashes')
    recv=delivery(root/'endpoint.json',72)
    q=dev['groups']['50'][winner]
    good=(q['mean_full_gain']>=.2 and q['pooled_gain']>=.1 and q['wins']>=5 and all(dev['groups'][l][winner]['mean_full_gain']>=-.1 for l in ['200','1000']))
    require((good and recv['candidate']['warm_p95']<=100/3)==decision['enter_new_windows']==anchor, 'prespecified development gate')
    if anchor:
        require(sum(x['identity_color_values'] for x in identity)==dev['identity_color_values']==214990848 and max(x['max_lsb'] for x in identity)==0,'exact original RGB identity')
        probe=read(root/'endpoint.json')['additional_history_perturbation_changed_values']
        require(probe['current']==0 and probe['candidate']>0, 'additional registered history isolated')
    else:
        require(not (root/'fresh').exists(),'closed first-stage windows')
    return dict(selected=winner,admitted=bool(good),mean_dark_db=q['mean_full_gain'],pooled_dark_db=q['pooled_gain'],receipt=recv)


def verify(base,source_audit=None):
    parent=base/'cfa-camera-transfer';design=read(parent/'design.json')
    root=parent/'anchored-student'
    old=development(parent/'causal-student',design,False)
    new=development(root,design,True)
    frozen=read(root/'FROZEN.json')
    require(frozen['decision']==sha(root/'DECISION.json') and frozen['scorer']==sha(root/'confirmation.py'),'frozen scorer')
    starts=frozen['new_starts']
    occupancy=lambda intervals:{s+i for s in intervals for i in range(12)}
    require(len(occupancy(starts))==9*12 and not occupancy(starts)&occupancy(design['train']+design['previous_test']+design['test']), 'independent temporal windows overlap')
    output=root/'fresh/results.json'
    if not output.is_file():
        return dict(status='pending',development=[old,new],fresh_windows=len(list((root/'fresh/scores/fast').glob('*/*.json'))))
    report=read(output);missions=sorted(set(design['folds']['train']) | set(design['folds']['holdout']))
    require(report['missions']==missions and report['windows']==72 and len(starts)==9,'fresh paired assignments')
    scores={l:{k:[] for k in ['anchor','current','history','distilled','bm4','five']} for l in ['50','200','1000']}
    for m in missions:
        values={l:{k:[] for k in arms} for l,arms in scores.items()}
        for s in starts:
            raw=root/'fresh/raw'/m/f'{s}.npz';checksum=sha(raw)
            with np.load(raw) as ar:
                require(np.array_equal(ar['ids'],np.arange(s,s+12)) and np.max(np.abs(np.diff(ar['centers'])-.1))<.002,'nonadjacent physical source')
                require(all(ar[f'raw_{l}'].shape==(12,216,384) and ar[f'raw_{l}'].dtype==np.uint16 for l in scores),'simulated single-site packet')
            for bench in ('fast','five'):
                row=read(root/'fresh/scores'/bench/m/f'{s}.json')
                require(row['mission']==m and row['start']==s and row['payload']==checksum and m not in design['folds'][row['trained']],'inconsistent matched source')
                for l,arms in row['results'].items():
                    for k,v in arms.items():
                        values[l][k].append(metrics(v))
        for l,arms in values.items():
            for k,ls in arms.items():
                require(len(ls)==9,'incomplete method');scores[l][k].append(np.mean(ls,axis=0))
    candidate=frozen['choice'].split('-')[0];gains={}
    for l,arms in scores.items():
        g=report['groups'][l];a=np.array(arms[candidate]);gains[l]={}
        for k,items in arms.items():
            b=np.array(items);v=contrast(a,b);r=g['vs'][k]
            near(v,[r['mean'][0],r['pooled_db'],r['wins']],l+' '+k+' fresh camera contrast')
            near((b[:,2:4]-a[:,2:4]).mean(0),r['mean'][2:4],l+' '+k+' physical angle')
            near(((a[:,4]-b[:,4])*100).mean(),r['mean'][4],l+' '+k+' geometric validity')
            near(a[:,0]-b[:,0],[r['per_mission_db'][m] for m in missions],'individual camera effects')
            gains[l][k]=dict(mean_db=v[0],pooled_db=v[1],mission_wins=v[2])
    recv=delivery(root/'fresh/endpoint.json',144)
    a=gains['50']['anchor']
    ok=a['mean_db']>=.2 and a['pooled_db']>0 and report['groups']['50']['vs']['anchor']['ci'][0][0]>0 and recv['candidate']['warm_p95']<=100/3
    require(bool(ok)==report['primary_pass'],'fresh gate')
    origin=None if source_audit is None else source_audit(root/'fresh/raw',starts[0],frozen['seed'])
    return dict(status='verified',original_bytes=origin,development=[old,new],same_recordings=8,fresh_windows=72,simulated_inputs=2592,gains=gains,receipt=recv,primary_pass=bool(ok))


def execution(root):
    output=root/'execution/results.json'
    if not output.is_file():
        return dict(status='pending',completed=len(list((root/'execution/records').glob('*/*.json'))))
    report=read(output);rows={}
    for p in (root/'execution/records').glob('*/*.json'):
        r=read(p);key=(r['group'],r['mission'],r['start'],r['light'],r['quota'],r['implementation'])
        require(key not in rows and len(r['rows'])==12,'quota timing duplicate or missing packet')
        require(all(set(v[1])<=set(r['cpus']) for _,v in r['cpu_workers'][1].items()),'inference worker exceeded quota')
        rows[key]=r['rows']
    require(len(rows)==216,'engineering quota schedule')
    timing={}
    for group,n in [('dev',72),('fresh',144),('all',216)]:
        for quota in ('1E','1P','2E','2P'):
            seq={}
            for arm in ('parent','original','optimized'):
                vals=[r for k,v in rows.items() if k[-2:]==(quota,arm) and (k[0]==group or group=='all') for r in v]
                require(len(vals)==n and max(e['max_lsb'] for e in vals)<=1,'full receiver')
                byid={k[:-1]:[e['raw_crc'] for e in v] for k,v in rows.items() if k[-2:]==(quota,arm) and (k[0]==group or group=='all')}
                if seq:require(seq==byid,'engineering input bytes differ')
                seq=byid
                q=report['groups']['/'.join((group,quota,arm))]
                data=np.array([v['raw_ready_to_rgb_rx_ms'] for v in vals])
                released=[v['source_due_to_rgb_rx_ms']-v['source_jitter_ms'] for v in vals]
                near(np.quantile(data,[.5,.95,.99]),q['raw_all'],'engineering all-input latency')
                near(np.quantile(released,[.5,.95,.99]),q['actual_source_release'],'sender-to-receiver latency')
                require(int(sum(data<=100/3))==q['within_33_raw'],'engineering deadline count')
                timing['/'.join((group,quota,arm))]=dict(p95=q['raw_all'][1],released_p95=q['actual_source_release'][1],on_time=q['within_33_raw'])
    return dict(status='verified',host_rgb_receipts=sum(map(len,rows.values())),resource_allocations=4,timing=timing)


def archive(base):
    from pathlib import PurePosixPath
    import tarfile
    root=base/'cfa-camera-transfer/anchored-student'
    file=root/'camera-residual-cpu.tar.gz'
    if not file.exists():
        return {}
    if not (root/'portable-check.json').exists():
        raise BlockingIOError('new camera residual archive extraction verification')
    chk=read(root/'portable-check.json')
    require(chk['sha256']==sha(file) and chk['frames']==144 and chk['channels']==35831808 and chk['max_lsb']==0 and chk['optimized_max_lsb']<=1 and chk['rejected_inputs']==15,'exported camera residual')
    members={}
    with tarfile.open(file) as pack:
        for v in pack:
            path=PurePosixPath(v.name)
            require(path.parts[0]=='camera_residual' and not path.is_absolute() and '..' not in path.parts and v.isfile(),'safe source archive')
            n=str(path.relative_to('camera_residual'));require(n not in members,'repeated archive member')
            members[n]=pack.extractfile(v).read()
    manifest={n:h for h,n in (s.split('  ',1) for s in members['SHA256SUMS'].decode().splitlines())}
    require(set(manifest)==set(members)-{'SHA256SUMS'},'complete archive manifest')
    for n,h in manifest.items():
        require(hashlib.sha256(members[n]).hexdigest()==h and members[n]==(root/'portable/camera_residual'/n).read_bytes(),'matching shipped file '+n)
    for f in ('train','holdout'):
        require(members[f+'-residual.pt']==(root/'weights'/f/'3200-history.pt').read_bytes(),'camera residual weight '+f)
    shipped=read(root/'portable-delivery.json')
    events=[v for rows in shipped['records'].values() for v in rows]
    require(len(events)==144 and sum(v['changed'] for v in events)==3 and max(v['max_lsb'] for v in events)==1,'shipped full RGB delivered on two folds')
    near(np.quantile([v['raw_ready_to_rgb_rx_ms'] for v in events],[.5,.95,.99]),shipped['stats']['raw_all'],'shipped actual CRC receiver clock')
    require(members['raw_camera/weights.pt']==(root.parent/'raw_camera/weights.pt').read_bytes() and members['holdout.pt']==(root/'parents/holdout.pt').read_bytes(),'exact trained camera parent')
    for k in ('fused.cpp','fused.so'):
        require(members[k]==(root/'execution'/k).read_bytes(),'camera residual native implementation')
    return {str(file.relative_to(base)):dict(bytes=file.stat().st_size,sha256=chk['sha256'],files=len(members),source_or_manifest_files=len(manifest),execution_record='portable-check.json')}


def camera_rate30(base):
    import zlib
    root=base/'cfa-camera-transfer/anchored-student/rate30'
    if not (root/'transfer-results.json').is_file() or not (root/'results.json').is_file():
        return dict(status='pending',sustained=len(list((root/'records').glob('*.json'))),motor=len(list((root/'motor').glob('*/*.json'))),secondary_transport=len(list((root/'transfer').glob('*.json'))))
    report=read(root/'results.json');second=read(root/'transfer-results.json')
    origins={};ground={}
    for p in (root/'arrays').glob('*.npz'):
        with np.load(p) as ar:
            n=len(ar['raw']);require(n==96 and np.all(np.diff(ar['ids'])==1),'uninterrupted camera sequence')
            src=p.stem;k=src.split('-')[0]
            near(np.diff(ar['centers']),np.full(n-1,.1 if k=='grand' else 1/30),'native exposure centers',eps=.002)
            origins[src]=[zlib.crc32(arr) for arr in ar['raw']]
            if k=='native':
                for st in (38,98):
                    with np.load(base/'cfa-independent/images'/src.split('-')[1]/f'{st}.npz') as raw:
                        a=slice(st-38,st-38+12)
                        require(np.array_equal(raw['raw_50'],ar['raw'][a]) and np.array_equal(raw['sharp'],ar['sharp'][a]),'native source RAW and sharp')
    require(len(origins)==4,'four real-time sources')
    output={}
    for stage,folder,expected in [(report['stress'],'records',24),(second,'transfer',48)]:
        files=list((root/folder).glob('*.json'));require(len(files)==expected,'source/arm/quota/transfer schedule')
        groups={};transport_crc={}
        for p in files:
            r=read(p);s=r['source'];q={ (22,):'1E',(10,):'1P',(8,10):'2P'}[tuple(r['cpu'])];arm=r['variant'];e=r['rows']
            require([v['raw_crc'] for v in e]==origins[s],'stress RAW does not match acquisition')
            times=np.array([v['received'] for v in e]);due=np.array([v['due'] for v in e]);ready=np.array([v['ready'] for v in e]);begin=np.array([v['worker_start'] for v in e])
            require(np.all(np.diff(times)>0) and np.all(np.diff(ready)>0) and np.all(begin>=ready),'causal delivery clocks')
            near(np.diff(due)/1e9,np.ones(95)/30,'real thirty-Hz scheduled source',eps=1.1e-9)
            near(np.searchsorted(times,due+round(1e9/30),side='right')-1,[v['active_id'] for v in e],'RGB actually received by deadline')
            near(np.searchsorted(ready,begin,side='right')-np.arange(len(e))-1,[v['queue_behind_at_pick'] for v in e],'queued frame depth')
            colors=[v['rgb_crc'] for v in e];key=(s,q,arm)
            if key in transport_crc:require(transport_crc[key]==colors,'full independent received RGB differs by transport')
            transport_crc[key]=colors
            label='/'.join([s.split('-')[0],q,arm]+([r['transport']] if folder=='transfer' else []))
            groups.setdefault(label,[]).extend(e)
        for k,events in groups.items():
            src=np.array([(e['received']-e['due'])*1e-6 for e in events]);m=stage['groups'][k]
            require(len(events)==m['frames']==192 and int(sum(src<=100/3))==m['deadline_from_scheduled'],'sustained deadline denominator')
            near(np.quantile(src,[.5,.95,.99]),m['scheduled_ms'],'sustained RAW release to full RGB')
        output[folder]=dict(windows=len(files),verified_rgb=sum(map(len,groups.values())),groups={k:dict(p95=stage['groups'][k]['scheduled_ms'][1],by_deadline=stage['groups'][k]['deadline_from_scheduled']) for k in groups})
    from collections import defaultdict
    arms=defaultdict(list);case_ids=set();tick_count=0;point={}
    for p in (root/'motor').glob('*/*.json'):
        r=read(p);w,st,l,ms,adc,k=r['job'];job=w,st,k;require(job not in case_ids and (l,ms,adc)==(50,20,2),'duplicate actuator case');case_ids.add(job)
        if (w,st) in point:require(point[w,st]==r['point'],'actuator tracks different initial targets')
        point[w,st]=r['point']
        hw={a['i']:a['crc'] for a in r['logs']}
        for cmd in r['motor']:
            require(len(cmd['joints'])==12 and np.isfinite(cmd['joints']).all() and cmd['recv']>=cmd['wrote'],'received joint payload')
            require(cmd['feature_recv'] is None or cmd['feature_recv']<=cmd['nominal'],'actuator accepted future feature')
            if cmd['fid']>=0:require(hw[cmd['fid']]==cmd['crc'],'point/RGB/command ID mismatch')
        for f in r['frames']:
            i=f['i'];cut=r['stamps'][i]['center']+1e9/30
            settled=[cmd for cmd in r['motor'] if cmd['recv']<=cut and cmd['fid']>=0]
            require(f['buf_fid']==(settled[-1]['fid'] if settled else -1) and f['fresh']==any(cmd['fid']==i for cmd in settled),'strict acted-by-deadline score')
            arms[k].append(f)
        tick_count+=len(r['motor'])
    require(len(case_ids)==144 and len(point)==24 and tick_count==report['motor']['received_12d']==4320,'native actor case assignment')
    for k,events in arms.items():
        ref=report['motor']['groups'][k]
        require(len(events)==288 and sum(v['fresh'] for v in events)==ref['timely_own'],'12D timely own frame')
        near([np.mean([v[t] for v in events]) for t in ('own_db','buf_db','own_epe','buf_epe')],[ref[t] for t in ('own_psnr','buffer_psnr','own_epe','applied_epe')],'acted RGB/geometry')
    return dict(status='verified',real_rate_stress=output,native_actor=dict(cases=144,frames=1728,received_12d=tick_count,worlds=12))


def progressive(base):
    root=base/'cfa-camera-transfer/anchored-student/rate30/progressive'
    if not (root/'development.json').is_file():return dict(status='pending')
    report=read(root/'development.json');design=read(root/'design.json')
    require(len(design['development'])==len(design['conditional_confirmation'])==12 and not set(design['development'])&set(design['conditional_confirmation']),'progressive assignment')
    if not report['admitted']:require(not (root/'conditional_confirmation').exists(),'closed follow-on worlds')
    out={}
    for mode in design['modes']:
        rows=[];base_ids=set();revision_ids=set();skips=versions=commands=0
        for w in design['development']:
            for st in design['starts']:
                r=read(root/'development'/w/f'{st}-{mode}.json')
                require(r['job']==[w,st,50,20,2,mode],'progressive job')
                ids={(a['i'],a['slot']):a['crc'] for a in r['logs']}
                require(all((i,0) in ids for i in range(12)) and len(ids)==len(r['logs']),'missing initial real RGB')
                stamps=r['stamps']
                for x in r['logs']:
                    require(stamps[x['i']]['crc']==x['raw_crc'],'two-stage source parity')
                versions+=sum(slot for _,slot in ids);skips+=len(r['skipped_revisions'])
                prev=(-1,-1)
                for c in r['motor']:
                    require(len(c['joints'])==12 and np.isfinite(c['joints']).all() and c['recv']>=c['wrote'],'two-stage 12D receipt')
                    if c['fid']>=0:
                        key=c['fid'],c['slot'];require(key>=prev and ids[key]==c['crc'] and c['feature_recv']<=c['nominal'],'out-of-order revision used')
                        (revision_ids if c['slot'] else base_ids).add((w,st,c['fid']));prev=key
                commands+=len(r['motor'])
                for f in r['frames']:
                    cut=stamps[f['i']]['center']+1e9/30;used=[c for c in r['motor'] if c['fid']>=0 and c['recv']<=cut]
                    require(f['fresh']==any(c['fid']==f['i'] for c in used),'action deadline')
                    require((f['buf_fid'],f['buf_slot'])==((used[-1]['fid'],used[-1]['slot']) if used else (-1,-1)),'applied revision')
                    rows.append(f)
        count=report['counts'][mode]
        require(len(rows)==count['base_published']==288 and commands==count['commands']==720,'complete two-stage denominator')
        require(len(base_ids)==count['base_ids_actually_used'] and len(revision_ids)==count['revision_ids_actually_used'] and versions==count['revision_published'] and skips==count['late_revisions_skipped'],'revision counts')
        if mode=='progressive':require(versions+skips==288,'unreported optional revisions')
        stats=[np.mean([f['fresh'] for f in rows]),np.mean([f['buf_db'] for f in rows]),np.mean([f.get('own_revision_db',f['own_base_db']) for f in rows]),np.mean([f['buf_epe'] for f in rows])]
        near(stats,report['means'][mode][:4],'two-stage functional result')
        out[mode]=dict(means=stats,revisions_published=versions,revisions_used=len(revision_ids),timely=sum(f['fresh'] for f in rows),joint_commands=commands)
    candidate=out['progressive']['means'];controls=[out[k]['means'] for k in ('base1','base2')]
    gates=[candidate[1]>=max(v[1] for v in controls)+.015,candidate[0]>=max(v[0] for v in controls)-1/288-1e-12,candidate[3]<=min(v[3] for v in controls)+.020,out['progressive']['revisions_used']>=12]
    require(bool(all(gates))==report['admitted'],'progressive development decision')
    require(report['optical_oracle']['base2'][2]>=report['optical_oracle']['base2'][3]>0,'oracle recorded')
    guard=read(root.parent/'stale-guard/results.json')
    smoke=read(root.parent/'stale-guard/development/0001/38-progressive.json')
    base_logs={v['i']:v for v in smoke['logs'] if v['slot']==0}
    dropped=[v for v in smoke['skipped_revisions'] if v['i']==2]
    require(len(base_logs)==guard['base_frames']==12 and guard['injected_ms']==75 and len(dropped)==1 and len(smoke['motor'])==guard['joint_packets']==30,'stale-revision fault injection')
    near((dropped[0]['done']-base_logs[3]['feature'])*1e-6,guard['next_base_was_already_published_by_ms'],'next base did not wait for delayed work')
    require(guard['next_base_was_already_published_by_ms']>0 and all((v['fid'],v['slot'])<=(w['fid'],w['slot']) for v,w in zip(smoke['motor'],smoke['motor'][1:])),'stale job overruled new input')
    return dict(status='verified',worlds=12,arms=out,followup_admitted=report['admitted'],same_id_oracle_to_two_core_base_db=report['optical_oracle']['base2'][3],fault_injection=guard)
