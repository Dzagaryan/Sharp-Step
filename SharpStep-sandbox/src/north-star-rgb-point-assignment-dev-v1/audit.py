"""Separate photo-to-action and geometry diagnostics on the established source."""
import json,hashlib,sys,time
from pathlib import Path
import numpy as np
import cv2
from scipy import stats
from measure import H,RUNS,A,B,rd,wr,MODES
from selector import choose,choose_rule,angles,DESIRED,analyze
from point import assign

def digest(folder):
    return hashlib.sha256(folder.read_bytes()).hexdigest()

def audit():
    cv2.setNumThreads(1)
    costs={k:[] for k in ['old','T']};source={};diag={};paird={}
    for phase,states in [('A',A),('B',B)]:
        stage=rd(H/f'phase-{phase}.json')
        pack=RUNS/('north-star-affine-ready-notify-dev-v1' if phase=='A' else 'north-star-ready-point-prospective-v1')
        diff=np.array([x['act']['penalty']-y['act']['penalty'] for x,y in zip(stage['ready-affine']['B']['routes'],stage['ready-affine']['T']['routes'])])
        ci=stats.t.interval(.95,len(diff)-1,loc=diff.mean(),scale=stats.sem(diff))
        paird[phase]=dict(n=len(diff),per_route=diff.tolist(),mean=float(diff.mean()),sd=float(np.std(diff,ddof=1)),interval=list(map(float,ci)))
        for name in states:
            case=name+'-ready-affine';scores=rd(pack/'scores'/(case+'.json'));rr=scores['rows'][:60];scores_local=rd(H/'scores'/phase/(case+'.json'))
            selected=scores_local['choice'];cs=scores_local['candidates'];old=cs[selected['B']]
            with np.load(pack/'cases'/case/'vision/frames.npz') as z:im=z['enhanced'][0]
            gray=cv2.cvtColor(im,cv2.COLOR_RGB2GRAY)
            assert np.array_equal(assign(im,gray),old['xy']) and np.array_equal(choose(im,gray),cs[selected['T']]['xy'])
            for method in MODES:assert np.array_equal(choose_rule(im,gray,method),cs[selected[method]]['xy'])
            for j in range(12):
                batch=['old','T'] if j%2==0 else ['T','old']
                for mode in batch:
                    st=time.perf_counter_ns();out=(assign if mode=='old' else choose)(im,gray);end=time.perf_counter_ns()
                    if j>=2:costs[mode].append((end-st)/1e6)
            qualified=bool(scores['anchor']['qualified'] and scores['anchor']['exact_valid'])
            source_good_action_bad=0;ideal_held=0;both=0;motion=[]
            for v in rr:
                c,a=v['center_truth'],v['act_truth']
                if not qualified or c is None or a is None:continue
                both+=1
                displacement=float(np.linalg.norm(np.asarray(a)-c));motion.append(displacement);ideal_held+=displacement<=1.5
                source_good_action_bad+=v['center_error_px'] is not None and v['center_error_px']<=1.5 and (v['act_error_px'] is None or v['act_error_px']>1.5)
            diag[name]=dict(n=60,qualified=qualified,available_candidates=len(cs),qualified_candidates=sum(c['qualified'] for c in cs),source_and_act_visible=both,
                correct_if_exact_center_held=int(ideal_held),observed_source_correct_action_bad=sum(1 for v in rr if qualified and
                    v['center_error_px'] is not None and v['center_error_px']<=1.5 and (v['act_error_px'] is None or v['act_error_px']>1.5)),
                observed_source_correct_action_bad_both_visible=int(source_good_action_bad),median_displacement_px=None if not motion else float(np.median(motion)))
            source[name]=dict(first_rgb_sha=hashlib.sha256(im).hexdigest(),original_xy=old['xy'],frozen_xy=cs[selected['T']]['xy'])
    wr(H/'audit.json',dict(available_only_caused_frames=source,source_to_motor=diag,paired_penalty=paird,first_image_selection_cpu_ms={
        k:dict(n=len(v),p50=float(np.median(v)),p95=float(np.percentile(v,95)),maximum=max(v)) for k,v in costs.items()}))
if __name__=='__main__':audit()
