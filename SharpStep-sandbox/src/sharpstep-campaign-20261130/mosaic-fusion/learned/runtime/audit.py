"""Integrity checks for the study-level conclusions and the shipped source archive."""
from pathlib import Path
import csv,hashlib,json,re
HERE=Path(__file__).resolve().parent
def read(p):return json.loads(Path(p).read_text())
out={}
for tag in ('3p','4p','6e','6emt','4prep'):
    q=read(HERE/f'outcomes-{tag}.json');arms=('base_refit','rgb') if tag=='4prep' else ('base','base_refit','detail_planes','rgb')
    records={}
    for arm in arms:
        rows=[r for p in (HERE/'clocks').glob(f'val-{arm}-{tag}-b*.csv') for r in csv.DictReader(p.open())]
        assignments={(r['key'],int(r['start']),int(r['l']),int(r['j'])) for r in rows}
        assert len(rows)==len(assignments)==1080
        assert {k for k,_,_,_ in assignments}=={f'{i:04}' for i in range(31,46)}
        assert {j for *_,j in assignments}==set(range(12))
        records[arm]=sum(float(r['final_ms'])<=100/3 for r in rows)
    f=q['fidelity']
    for k,v in f.items():
        assert v['n']==216*384*3*1080 and v['n']>0
    timed=records['rgb']/1080
    dark=q['contrasts']['50']['33-rgb-vs-base_refit']
    eq={m: max(abs(q['contrasts'][str(l)][m+'_error_mean'][0]) for l in (1000,200,50)) for m in arms}
    ge={m: max(abs(q['contrasts'][str(l)][m+'_error_mean'][2]) for l in (1000,200,50)) for m in arms}
    assert max(eq.values())<.002 and max(ge.values())<.002
    out[tag]={'frames_in_time':records,'total_per_arm':1080,'timing_gate_95':timed>=.95,'dark_functional_epe_ci':dark['epe'][:3],'dark_lower_ci_over_zero':dark['epe'][1]>0,'dark_point_epe_at_least_0.020':dark['epe'][0]>=.020,'dark_lower_ci_over_0.020':dark['epe'][1]>.020,'all_fidelity_under_registered_limit':all(v['max']<=1 and v['fraction_different']<=.001 for v in f.values()),'maximum_psnr_discrepancy_db':eq,'maximum_epe_discrepancy_px192':ge}
assert hashlib.sha256((HERE/'sharpstep-registered-rgb.tar.gz').read_bytes()).hexdigest()==(HERE/'bundle.sha256').read_text().split()[0]
(HERE/'verification.json').write_text(json.dumps(out,indent=1)+'\n')
for p in re.findall(r'\]\(([^ )]+)\)',(HERE/'README.md').read_text()):
    assert (HERE/p).exists(),p
