"""Score frozen fourth-series finalists and RGB controls on all frames of a fresh route cohort."""
import argparse
from collections import defaultdict
import time

import numpy as np
import torch

from campaign_models import network, predict, source
from candidate_confirmation import subset
from choice_cache import ANCHOR
from conditioned_candidates import ConditionedCandidates
from confirm import MODES, picture
from confirm_stats import main as summarize
from data import read
from detail_mixture import DetailMixture
from evaluate_study import metrics
from fourth_models import FourthAdapter, MECHANISMS
from fourth_test_design import ROOT, COHORT, DEST, ROSTER, DETAIL, comparisons, model_paths
from latent_exposure import LatentExposure
from optical_stream import OpticalStream
from screen import configure, SEEDS
from selection import digest
from sharp_choices import CandidateBank
from shutter_visibility import rows
from study_data import HERE, save_json, write_rows


def binary(module,path):
    module.load_state_dict(torch.load(path,weights_only=True,map_location='cpu'))
    return module.cuda().eval()


class Systems:
    def __init__(self,lock,seed):
        self.base=network(ANCHOR,'rgb',seed)
        self.bank=None
        self.models={}
        self.params={}
        verified=set()
        sizes=lambda m:sum(p.numel() for p in m.parameters())
        for name,arm in comparisons(lock):
            paths=model_paths(name,arm,seed)
            for p in paths:
                if p not in verified and digest(p)!=lock['files'][str(p)]:
                    raise ValueError(('Weights changed',p))
                verified.add(p)
            if name in MECHANISMS:
                m=binary(FourthAdapter(name),paths[-1])
            elif '__' in name:
                m=network(name,arm,seed)
            elif name=='center_only':
                m=binary(LatentExposure(),paths[-1])
            else:
                if not self.bank:
                    self.bank=binary(CandidateBank(),paths[1])
                adapter=DetailMixture(name) if name in DETAIL else ConditionedCandidates(name)
                m=binary(adapter,paths[-1])
            self.models[name,arm]=m
            self.params[name,arm]=sizes(m)+(sizes(self.base) if len(paths)>=2 else 0)+(sizes(self.bank) if len(paths)==3 else 0)

    def anchor(self,packet):
        return predict(ANCHOR,self.base,subset(packet,'rgb')).clamp(0,1).mul(255).round()/255

    def render(self,name,arm,packet,anchor):
        model=self.models[name,arm]
        if '__' in name:
            if not source(name):
                packet=(*packet[:2],packet[2][:,0],*packet[3:])
            return predict(name,model,packet)
        if name in MECHANISMS or name=='center_only':
            return model(packet,anchor)
        return model(packet,self.bank(packet[0],anchor))


@torch.inference_mode()
def profile(stream,systems,name,arm,dest):
    file=dest/'profile.json'
    if file.exists():
        return
    actual='full' if arm=='full_command_path' else arm
    mode='commands_in_predictor' if arm=='full_command_path' else 'native'
    packet,_=stream.numbered_batch([stream.keys[120]],actual,mode,True)
    times=[]
    for trial in range(15):
        torch.cuda.synchronize()
        then=time.perf_counter()
        anchor=systems.anchor(packet) if '__' not in name else None
        systems.render(name,arm,packet,anchor)
        torch.cuda.synchronize()
        if trial>=5:
            times.append((time.perf_counter()-then)*1000)
    save_json(file,dict(ms=float(np.median(times)),p95_ms=float(np.quantile(times,.95)),parameters=systems.params[name,arm],
              trials=len(times),definition='single full-frame GPU inference, all image stages included, precomputed causal inputs'))


def work(lock,phase):
    elected={lock['selected'][k] for k in ('full','balanced')}
    return [(n,a,m) for n,a in comparisons(lock) for m in (('native',) if phase=='native' else MODES[1:] if n in elected and a=='full' else ())]


def scorefile(name,arm,seed,mode):
    return DEST/f'{name}-{arm}-{seed}'/(mode+'.csv')


@torch.inference_mode()
def score(stream,lock,seed,phase,labels):
    tasks=work(lock,phase)
    if all(scorefile(n,a,seed,m).is_file() for n,a,m in tasks):
        return
    systems=Systems(lock,seed)
    examples={}
    for idx in (0,16,32):
        r=stream.routes[idx].r
        j=max(r['ids'],key=lambda j:float(labels[r['key'],j]['length_px']))
        examples[idx,j]=r['key']+'-'+str(j)
    for n,a in systems.models:
        profile(stream,systems,n,a,DEST/f'{n}-{a}-{seed}')
    intermediate=DEST/'routes'/f'{seed}-{phase}'
    for i,route in enumerate(stream.routes):
        r=route.r
        file=intermediate/(r['key']+'.csv')
        if file.exists():
            continue
        records=[]
        for start in range(0,len(r['ids']),2):
            keys=[(i,j) for j in r['ids'][start:start+2]]
            packet,target=stream.numbered_batch(keys,'full','native',True)
            anchor=systems.anchor(packet)
            variations={'native':packet}
            for name,arm,mode in tasks:
                used_mode='commands_in_predictor' if arm=='full_command_path' else mode
                if used_mode not in variations:
                    variations[used_mode]=stream.numbered_batch(keys,'full',used_mode,True)[0]
                actual='full' if arm=='full_command_path' else arm
                args=subset(variations[used_mode],actual)
                output=systems.render(name,arm,args,anchor)
                mse,psnr,ssim=metrics(output,target,mode=='native')
                for k,(_,j) in enumerate(keys):
                    records.append(dict(family=r['family'],route=r['key'],frame=j,arch=name,arm=arm,condition=mode,
                                        mse=mse[k],psnr=psnr[k],ssim=ssim[k]))
                    if (i,j) in examples and seed==SEEDS[0] and mode=='native':
                        images=DEST/'examples'
                        images.mkdir(exist_ok=True,parents=True)
                        for tag,img in [('input',args[0]),('sharp',target),(name+'-'+arm,output)]:
                            path=images/(examples[i,j]+'--'+tag+'.png')
                            if not path.is_file():
                                picture(img[k]).save(path)
        if len(records)!=len(tasks)*150:
            raise ValueError(('Route coverage',r['key']))
        write_rows(file,records)
        print(COHORT,phase,seed,r['key'],flush=True)
    by=defaultdict(list)
    for r in stream.routes:
        for record in rows(intermediate/(r.r['key']+'.csv')):
            tag=record['arch'],record['arm'],record['condition']
            by[tag].append({k:record[k] for k in ('family','route','frame','mse','psnr','ssim')})
    for tag in tasks:
        records=by[tag]
        if len(records)!=len(labels) or {(r['route'],int(r['frame'])) for r in records}!=set(labels):
            raise ValueError(('Missing or repeated frames',seed,tag))
        write_rows(scorefile(*tag[:2],seed,tag[2]),records)


def thresholds(lock):
    targets={'all_vs_best_rgb':30,'trajectory':10,'commands_after_trajectory':10,'sensors_after_commands':10}
    result=[]
    for r in rows(DEST/'gains.csv'):
        if r['group']=='strong' and r['arch']==lock['selected']['full'] and r['comparison'] in targets:
            t=targets[r['comparison']]
            result.append(dict(comparison=r['comparison'],target=t,gain=r['gain'],low=r['low'],high=r['high'],
                               point_reaches=float(r['gain'])>=t,lower_exceeds=float(r['low'])>t))
    if len(result)!=4:
        raise ValueError('Missing primary outcomes')
    write_rows(DEST/'target-check.csv',result)


def run(lock):
    configure()
    for f,h in {**read(ROOT/'test-design.json'),**lock['sources']}.items():
        if digest(HERE/f)!=h:
            raise ValueError(('Registered file changed',f))
    stream=OpticalStream(COHORT)
    roster=rows(ROSTER)
    labels={(r['route'],int(r['frame'])):r for r in roster}
    if set(labels)!={(r.r['key'],j) for r in stream.routes for j in r.r['ids']} or len(labels)!=len(roster) or len(labels)!=7200:
        raise ValueError('Fourth cohort roster incomplete')
    for phase in ('native','interventions'):
        for seed in SEEDS:
            score(stream,lock,seed,phase,labels)
        summarize(DEST,ROSTER,ROOT/'freeze.json')
        thresholds(lock)
        from followup_jobs import publish
        publish()


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('action',choices=['queue','register','score'])
    action=parser.parse_args().action
    if action=='queue':
        from fourth_test_design import queue
        queue()
    elif action=='register':
        from fourth_test_design import register
        register()
    else:
        run(read(ROOT/'freeze.json'))
