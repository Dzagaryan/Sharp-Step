"""Compare the same adapter trained on the established maneuver families and a new three-terrain sample."""
from collections import defaultdict
import time

import numpy as np
import torch

import fourth_screen
import choice_train as training
from balanced_development import ROOT
from campaign_models import network, predict
from choice_cache import ANCHOR
from choice_cohorts import mapping
from convergence_validation import PAIRS, compare
from data import read
from detail_study import measure
from fourth_models import FourthAdapter
from fourth_screen import ROOT as MAIN
from latent_study import baseline
from optical_stream import OpticalStream
from screen import configure, SEEDS
from selection import digest
from shutter_visibility import rows
from study_data import ARMS, HERE, IDENTITY, save_json, write_rows

SEED=SEEDS[0]
NAME='orthogonal_updates'
STUDY=ROOT/'training-comparison'


class Geometry(OpticalStream):
    def batch(self,picks,arm,side=None,device='cuda',dropout=None):
        packet,target=super().batch(picks,arm,side,device,dropout)
        rotation=[self.rot[i][j] if ARMS[arm][0] and (dropout is None or dropout[n][0]) else IDENTITY
                  for n,(i,j,x,y) in enumerate(picks)]
        r=torch.as_tensor(np.asarray(rotation),device=device)
        return (*packet[:2],torch.stack((packet[2],r),1),*packet[3:]),target


@torch.inference_mode()
def cache(data,labels):
    net=network(ANCHOR,'rgb',SEED)
    for i,route in enumerate(data.routes):
        r=route.r
        dest=ROOT/'cache'/r['key']
        if (dest/'frames.csv').is_file():
            continue
        js=[j for j in r['ids'] if int(labels[r['key'],j]['strong'])]
        if not js:
            continue
        dest.mkdir(exist_ok=True,parents=True)
        tmp=dest/'rgb.partial.npy'
        images=np.lib.format.open_memmap(tmp,mode='w+',dtype='u1',shape=(len(js),216,384,3))
        record=[]
        for pos in range(0,len(js),2):
            keys=js[pos:pos+2]
            args,target=data.batch([(i,j,0,0) for j in keys],'rgb')
            output=predict(ANCHOR,net,args).clamp(0,1).mul(255).round()
            arr=output.byte().permute(0,2,3,1).cpu().numpy()
            mse=(output-target.mul(255).round()).double().square().mean((1,2,3)).tolist()
            images[pos:pos+len(keys)]=arr
            record.extend(dict(route=r['key'],family=r['family'],frame=j,ordinal=pos+n,mse=mse[n]) for n,j in enumerate(keys))
        images.flush()
        del images
        tmp.replace(dest/'rgb.npy')
        write_rows(dest/'frames.csv',record)


class Population(training.Samples):
    def __init__(self,data,labels,role):
        roles={r['family']:r['role'] for r in rows(ROOT/'roles.csv')}
        self.data=data
        self.keys=[(i,j) for i,j in data.keys if roles[data.routes[i].r['family']]==role and int(labels[data.routes[i].r['key'],j]['strong'])]
        self.split=role
        self.anchors={}
        self.ordinal={}
        self.by_family=defaultdict(list)
        for i,j in self.keys:
            r=data.routes[i].r
            if i not in self.anchors:
                sub=ROOT/'cache'/r['key']
                self.anchors[i]=np.load(sub/'rgb.npy',mmap_mode='r')
                self.ordinal[i]={int(v['frame']):int(v['ordinal']) for v in rows(sub/'frames.csv')}
            self.by_family[r['family']].append((i,j))
        self.families=sorted(self.by_family)
        expected=sum(int(r['strong']) for r in rows(ROOT/'population.csv') if r['role']==role)
        if len(self.keys)!=expected or len(self.families)!=(12 if role=='train' else 6):
            raise ValueError(('Invalid strong population',role,expected,len(self.keys),len(self.families)))


def evaluate(datasets):
    index={}
    for train,p in [('previous',MAIN),('balanced',STUDY)]:
        for arm in ARMS:
            dest=p/'fits'/f'{NAME}-{arm}-{SEED}'
            model=FourthAdapter(NAME).cuda().eval()
            model.load_state_dict(torch.load(dest/'best.pt',map_location='cuda',weights_only=True))
            for tag,group in datasets.items():
                target=STUDY/'validation'/tag/train/(arm+'.csv')
                if not target.is_file():
                    write_rows(target,measure(group,baseline,model,arm,1))
                index[tag,train,arm]=mapping(rows(target),'mse')
    gains=[]
    for tag in datasets:
        for old,new in PAIRS:
            for t in ('previous','balanced'):
                gains.append(dict(validation=tag,training_before=t,training_after=t,before=old,after=new,
                                  **compare(index[tag,t,old],index[tag,t,new])))
        for arm in ARMS:
            gains.append(dict(validation=tag,training_before='previous',training_after='balanced',before=arm,after=arm,
                              **compare(index[tag,'previous',arm],index[tag,'balanced',arm])))
    write_rows(STUDY/'gains.csv',gains)


def main():
    configure()
    protocol=[ROOT/'roles.csv',ROOT/'design.json',ROOT/'training-protocol.txt',HERE/'balanced_training.py',
              HERE/'balanced_development.py',MAIN/'series-design.json']
    locked={str(f.relative_to(HERE)):digest(f) for f in protocol}
    design=STUDY/'registration.json'
    if design.exists() and read(design)!=locked:
        raise ValueError('Training transfer protocol changed')
    save_json(design,locked)
    while not (ROOT/'population.csv').is_file():
        time.sleep(20)
    data=Geometry(ROOT.name)
    labels={(r['route'],int(r['frame'])):r for r in rows(HERE/'groups'/(ROOT.name+'.csv'))}
    cache(data,labels)
    balanced_train,balanced_val=(Population(data,labels,k) for k in ('train','validation'))
    while not (MAIN/'launch-decision.json').is_file():
        if (MAIN/'search-decision.json').is_file() and read(MAIN/'search-decision.json')['strong_candidates']:
            return
        time.sleep(20)
    historical=training.Samples('historical')
    fourth_screen.ROOT=STUDY
    for arm in ARMS:
        fourth_screen.fit(balanced_train,historical,NAME,arm,SEED)
    fourth_screen.ROOT=MAIN
    while not all((MAIN/'fits'/f'{NAME}-{a}-{SEED}'/'done.json').is_file() for a in ARMS):
        time.sleep(20)
    evaluate({'flat':training.Samples('validation'),'all_three_terrains':balanced_val})
    from followup_jobs import publish
    publish()


if __name__=='__main__':
    main()
