"""Create the frozen independent exposure study from study design and TRAIN effects."""
from hashlib import sha256
import json
from pathlib import Path
import numpy as np
from scipy.stats import norm

HERE=Path(__file__).resolve().parent
RUNS=HERE.parent
old=json.loads((RUNS/'research-gs-active-exposure-v1/summary.json').read_text())
training=old['light']['1000']['by_trajectory']
primary=['pre_at_sensor_post','combined_vs_fixed_at_same_post']
sd=max(np.std([x['effects_positive_favorable'][name]['endpoint_px192'] for x in training.values()
               if x['effects_positive_favorable'][name]['endpoint_px192'] is not None],ddof=1) for name in primary)
critical=norm.ppf(1-.05/6)
complete=int(np.ceil(((critical+norm.ppf(.80))*sd/.020)**2))
enroll=int(np.ceil(complete/(5/6)))
balanced=15*int(np.ceil(enroll/15))
assert balanced==45
original=json.loads((RUNS/'go2-gs-corpus-v1/design.json').read_text())
surfaces=('flat','wave','uneven')
profiles=('straight','accelerate_brake','turn','lateral','changing_speed')
pairs=[(s,p) for _ in range(3) for s in surfaces for p in profiles]
rng=np.random.default_rng(287088)
order=rng.permutation(len(pairs))
clips=[]
for i,ix in enumerate(order):
    sf,pr=pairs[ix];seed=287001+i;g=np.random.default_rng(seed)
    template=next(c for c in original['clips'] if c['surface']==sf and c['profile']==pr and c['split']=='train')
    speed,yaw,lateral=g.uniform(.91,1.09),g.choice([-1,1])*g.uniform(.88,1.12),g.choice([-1,1])*g.uniform(.90,1.10)
    waypoints=np.array(template['command_waypoints'])*[1,speed,lateral,yaw]
    clips.append({'clip_id':f'{i+1:02d}','seed':seed,'split':'confirmation','surface':sf,'profile':pr,
                  'scene_seed':seed+3070000,'trajectory_group_id':f'active-confirm-{seed}',
                  'initial_pose':{k:float(g.uniform(-r,r)) for k,r in [('x',.3),('y',.3),('yaw',.2)]},
                  'command_waypoints':waypoints.round(6).tolist()})
design={k:original[k] for k in ('duration_s','warmup_s','sample_hz','control_hz','observer_transport_ms','camera_offset_m','fps','width','height','readout_ms','reference_clock')}
design.update(format='active-exposure-independent-confirmatory-v1',exposures_ms=[2,8,16],clips=clips)
(HERE/'design.json').write_text(json.dumps(design,indent=2)+'\n')
reg={'scope':'Independent confirmation using fresh physically simulated Go2 trajectories YYYYMMDD 20261125. All methods/thresholds/light before appearance of confirmation RGB. Separate from primary GS corpus including its unopened test.',
     'project_parent_sha256':sha256((RUNS/'research-gs-active-exposure-v1/registration.json').read_bytes()).hexdigest(),
     'train_evidence_sha256':sha256((RUNS/'research-gs-active-exposure-v1/summary.json').read_bytes()).hexdigest(),
     'capture_weights_sha256':sha256((RUNS/'research-gs-active-exposure-v1/capture-fits.npz').read_bytes()).hexdigest(),
     'sample_calculation':{'unit':'independent trajectory','sigma_observed_medium_light':float(sd),'one_sided_six_guard_bonferroni_z':float(critical),
         'power':.8,'scientific_threshold_px192':.020,'design_alternative_px192':.040,'margin_under_alternative_px192':.020,
         'target_evaluable':complete,'inflated_for_prior_sharp_support_5_of_6':enroll,'balanced_n':balanced,
         'caveat':'SD from only 5 evaluable TRAIN units. The design alternative 0.040 is twice the practical threshold. This does not imply adequate power for the observed pilot difference near 0.020. No power asserted for secondary or guardrail outcomes.'},
     'windows':{'start_frames_inclusive':[10,29,52,75],'captured_per_window':14,'warmup_unscored':2,'scored_each':12,'total_centers':45*4*12},
     'camera':'Validated GS scene/render and three underlying 2/8/16 ms N48 integrals. Add no unseen lux mapping, fixed photon levels 100/1000/10000, same ancestral capture, shared noise key. For geometrical support use a static near side wall, with world-local y=+-0.70m from initial camera and patterned room face plus normal objects. These walls repeat along x, hence their near corners may stay visible during forward motion. Scene integrity checked on native pose polyline only: if a fixed object intersects optical-center path expanded by 1 cm, try fixed offsets +0.48,-0.48,+0.96,-0.96 along y in this order and apply the first collision-free non-overlapping placement. For side walls, if camera approaches within 5cm, expand only that side to leave 5cm. No selection by RGB, sharp track count or method outcome.',
     'arms':'Exact previous pre/post 2x2 plus train-fixed and raw. Same old archived frozen network, motion estimator, fitted exposure policies at each light, seeds and cutoff semantics as parent. Primary at 1000e-. Dim and bright and modelled aperture close are secondary. Occlusion, missing tracks and zero-support trajectories are published.',
     'metrics':'Endpoint of near <=1m tracks conditional on sharp survival with cap2px at width192, retention and crop8 RGB PSNR. Same 12 frames; aggregate windows within trajectory then equal weight for each trajectory stratified by terrain. Record counts of initial geometric and eligible features before restoring, for every trajectory.',
     'inference':'Primary A is pre_at_sensor_post vs sensors/sensors. Primary B is full pre and post vs best train-fixed shutter with identical command post. Need lower one-sided familywise 95% endpoint improvements >=.020 vs BOTH and guardrails lower gain retention >=-3pp and PSNR >=-.10dB in both (6 simultaneous one-sided Bonferroni percentile cluster-bootstrap bounds alpha=.05/6, 20000 resamples stratified by surface, seed 287119). Full four-cell simple effects and interaction with descriptive CIs at every light. Post comparisons and oracle secondary. No combined superiority or online latency claim from these camera-only endpoints.',
     'coverage_and_missingness':'Enroll and report all 45, no replacement. Require at least one sharp eligible feature in every enrolled trajectory across its four prespecified windows to declare primary superiority. Missing study files or any zero support render the primary verdict inconclusive; report identifiable effects and missing bounds separately. Train-only evidence cannot substitute. Independently report each terrain and each maneuver, and state zero actual pre decision changes where applicable.',
     'compute':'Fast analytic capture specialization allowed only after proving equivalence to archived frozen GS implementation on separate TRAIN inputs. Sequential reuse of exact earlier-stage outputs permitted. No replication model selection on outcome.'}
(HERE/'registration.json').write_text(json.dumps(reg,indent=2)+'\n')
(HERE/'registration.sha256').write_text(''.join(f'{sha256((HERE/k).read_bytes()).hexdigest()}  {k}\n' for k in ('design.json','registration.json','register.py')))
print(reg['sample_calculation'])
