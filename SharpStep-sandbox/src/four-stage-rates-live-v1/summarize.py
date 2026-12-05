"""Keep initial and technical repeat results separate, report paired route estimates."""
import json,csv
from collections import defaultdict
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
from repeat import invalid
H=Path(__file__).resolve().parent
d=json.loads((H/'design.json').read_text())
defined=lambda x:[v for v in x if v is not None]
def avg(v):
    v=list(v)
    return float(np.mean(v)) if v and len(defined(v))==len(v) else None
def delta(a,b):return None if a is None or b is None else a-b
def details(cohort,s):
    e=json.loads((s/'events.json').read_text())
    q=np.load(s/'physics/trajectory.npz')
    cs=np.arange(6,66)
    z=q['camera_position_m'][0];quat=q['camera_orientation_wxyz'][0][:,[1,2,3,0]]
    r=Rotation.from_quat(quat).as_matrix();use=(q['time_s']>=cs[0]/30)&(q['time_s']<=(cs[-1]+1)/30)
    base=z-np.einsum('nij,j->ni',r,np.array(d['camera_offset_m']))
    tilt=np.rad2deg(np.arccos(r[:,2,2].clip(-1,1)))
    elig=set(map(int,cs));acts=[a for a in e['acts'] if a['selected'] in elig]
    heights=base[use,2];tilts=tilt[use];med=json.loads((s/'physics/metadata.json').read_text())
    sc=next(row for row in d['clips'] if s.name.startswith(row['clip_id']+'-'))
    wh=np.load(s/'wall-clock.npz')
    centers=np.interp((np.arange(72)+.5)/30,wh['time_s'],wh['host_s'])
    return dict(eng_ok=not invalid(s),body_h_min_m=float(heights.min()),tilt_max_deg=float(tilts.max()),height_tilt_ok=bool(heights.min()>=.20 and tilts.max()<=50),resets=med['reset_environments'],seen_marker=sum(a['marker'] is not None for a in acts),selected=len(acts),initial_forward=sc['command_waypoints'][2][1],rate_fps=71/(centers[-1]-centers[0]),cadence_p95=float(np.quantile(1000*np.diff(centers),.95,method='inverted_cdf')))

def grouped(rows):
    groups=defaultdict(list)
    for row in rows:groups[row['arm']].append(row)
    output={}
    for arm,lst in groups.items():
        output[arm]=dict(n=len(lst),engineering_pairs=sum(row['engineering_pair'] for row in lst),common_points=sum(v['common_points'] for v in lst),nonempty_routes=sum(v['supported_windows']>0 for v in lst))
        for key in ('ready_gain','motor_gain','ready_A','ready_comp','motor_A','motor_comp','coverage_A','coverage_comp','wait_A','wait_comp','psnr','psnr_crop','epe','retention_pp','all_epe','warp_psnr_A','post_psnr_A','warp_psnr_comp','post_psnr_comp','post_vs_raw_A','post_vs_raw_comp','timeout_comp'):
            output[arm][key]=avg(row[key] for row in lst)
        output[arm]['conditional_finite_motor_gain']=avg(defined(row['motor_gain'] for row in lst))
        output[arm]['finite_motor_pairs']=sum(row['motor_gain'] is not None for row in lst)
        output[arm]['quality_tolerance_pass_routes']=sum(row['psnr']>=-.1 and row['psnr_crop']>=-.1 for row in lst)
    return output

def collect(cohort,score):
    rows=[];extras={};all_case={}
    for fname in sorted((H/score).glob('*.json')):
        data=json.loads(fname.read_text())
        route,arm=data['route'],data['arm'];a=data['A'];b=data['comparison']
        for name,principal in [('A',a),(arm,b)]:
            if route+'-'+name not in extras:extras[route+'-'+name]=details(cohort,H/cohort/f'{route}-{name}')
            all_case[route+'-'+name]=dict(principal,**extras[route+'-'+name])
        ta,tb=a['timing'],b['timing']
        select=[r for r in data['tracks'] if r['common']>0]
        def score_key(name,method,k,selected):
            # A planned window without any sharp-visible point has undefined conditional quality.
            # Endpoint uses the same world points in the two policies.
            return avg(w['arms'][name][method][k] for w in selected)
        ea,eb=[score_key(n,'post','epe',select) for n in ['A',arm]]
        ra,rb=[score_key(n,'post','retention',select) for n in ['A',arm]]
        za,zb=[score_key(n,'post','all_epe',data['tracks']) for n in ['A',arm]]
        ph=lambda m,k,g='scene_full':m['photo'][k][g]
        row=dict(route=route,arm=arm,engineering_pair=bool(extras[route+'-A']['eng_ok'] and extras[route+'-'+arm]['eng_ok']),ready_gain=delta(tb['ready_p95'],ta['ready_p95']),motor_gain=delta(tb['motor_p95'],ta['motor_p95']),ready_A=ta['ready_p95'],ready_comp=tb['ready_p95'],motor_A=ta['motor_p95'],motor_comp=tb['motor_p95'],coverage_A=ta['selected']/60,coverage_comp=tb['selected']/60,wait_A=ta['wait_p95'],wait_comp=tb['wait_p95'],timeout_comp=tb['timeouts'],supported_windows=len(select),common_points=sum(r['common'] for r in select),psnr=ph(a,'post')-ph(b,'post'),psnr_crop=ph(a,'post','scene_crop8')-ph(b,'post','scene_crop8'),epe=delta(ea,eb),retention_pp=None if ra is None else 100*(ra-rb),all_epe=delta(za,zb),warp_psnr_A=ph(a,'warp')-ph(a,'raw'),post_psnr_A=ph(a,'post')-ph(a,'warp'),warp_psnr_comp=ph(b,'warp')-ph(b,'raw'),post_psnr_comp=ph(b,'post')-ph(b,'warp'),post_vs_raw_A=ea-score_key('A','raw','epe',select) if ea is not None else None,post_vs_raw_comp=eb-score_key(arm,'raw','epe',select) if eb is not None else None)
        rows.append(row)
    return rows,all_case

def print_table(groups):
    print('| Сравнение с A | N | Прошло темп | Выигрыш p95 RGB, мс | Выигрыш p95 мотора, мс | Δ PSNR full, дБ | Δ PSNR crop8 | Δ EPE | Δ retention, п.п. |')
    print('| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |')
    for arm in sorted(groups):
        x=groups[arm]
        fmt=lambda v,dig:'∞ / не определён' if v is None else f'{v:.{dig}f}'
        print('|',arm,'|',x['n'],'|',x['engineering_pairs'],'|',fmt(x['ready_gain'],1),'|',fmt(x['motor_gain'],1),'|',fmt(x['psnr'],3),'|',fmt(x['psnr_crop'],3),'|',fmt(x['epe'],3),'|',fmt(x['retention_pp'],2),'|')

if __name__=='__main__':
    report={}
    for cohort,score in [('cases','scores'),('technical-repeat','scores-repeat'),('cadence-diagnostic','scores-cadence')]:
        rows,case=collect(cohort,score);grp=grouped(rows)
        report[cohort]=dict(arms=case,paired_by_route=rows,groups=grp,engineering_only=grouped([r for r in rows if r['engineering_pair']]))
        if rows:
            print('\n## '+{'cases':'Первичная серия','technical-repeat':'Технический повтор','cadence-diagnostic':'Повтор второго блока из-за длинного времени обработки у B'}[cohort]+'\n');print_table(grp)
    (H/'summary.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
