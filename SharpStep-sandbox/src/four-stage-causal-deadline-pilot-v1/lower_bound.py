"""Separate feasible observed use from identification of the last feasible motor tick."""
import json
from pathlib import Path

HERE=Path(__file__).resolve().parent
results=json.loads((HERE/'results.json').read_text())
rows=[]
for route in results['routes']:
    assert route['clone']['pass']
    doses=route['doses'];base=doses['clone'];delay=doses['lag1']
    witness=lambda x:(x['common_prefix'] and x['common_visible']==10 and x['source_correct'] and x['use_correct']
                      and x['selected'] is not None and x['harm_px']<=4)
    assert witness(base) and witness(delay)
    assert len(delay['actual_joint_change_ticks'])>0 and delay['selected']==base['selected']+1
    assert doses['lag2']['selected'] is None and doses['omit']['selected'] is None
    rows.append(dict(route=route['route'],frame=route['frame'],native_use_tick=base['selected'],
                     native_use_age_ms=base['age_ms'],latest_tested_good_tick=delay['selected'],
                     latest_tested_good_age_ms=delay['age_ms'],peak_worsening_at_late_use_px=delay['harm_px'],
                     directly_observed_bad_use=None,latest_feasible_tick_exactly_known=False))
out=dict(assigned=len(rows),with_tested_good_next_tick=len(rows),with_identified_last_tick=0,
         interpretation='Discrete lower bound on latest acceptable applied age for the same RGB, original context and 300-ms 4-px criterion.',rows=rows)
(HERE/'observed-safe-ages.json').write_text(json.dumps(out,indent=2,ensure_ascii=False)+'\n')
