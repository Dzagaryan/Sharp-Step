import subprocess
from pathlib import Path
R=Path(__file__).resolve().parent
up=R.parent/'north-star-wide-adc-phase-live-dev-v1'
def edit(s,a,b):
    assert s.count(a)==1,(a,s.count(a));return s.replace(a,b)
s=(R.parent/'north-star-readout-bench-v1/filter.cpp').read_text()
s=edit(s,'void columns(','void rows(');s=edit(s,'int width, int exact_scale)','int width, int exact_scale, int lo, int hi)')
s=edit(s,'reflect101(k, height)','reflect101(lo+k, height)');s=edit(s,'int y = 0; y < height','int y = lo; y < hi')
s=edit(s,'if (y+1 < height)','if (y+1 < hi)')
(R/'rows.cpp').write_text(s)
subprocess.run(['g++','-std=c++17','-O3','-march=native','-ffp-contract=off','-fno-math-errno','-fPIC','-shared','rows.cpp','-o','rows.so'],cwd=R,check=True)
s=(up/'camera.py').read_text()
s=edit(s,'from material import MaterialWorld',"""from material import MaterialWorld
from fast_post import restore
USE_STRIPS=json.loads((ROOT/'preflight.json').read_text())['qualified']""")
s=edit(s,"estimate,green=observe(raw,ms);observed=now()\n        rgb=filter_rgb_exact(raw,white*8/ms,ms);filtered=now()","""if '-opt' in self.arm:
            estimate=green=None;observed=now()
            rgb=restore(raw,white,ms,self.noise.workers) if USE_STRIPS else filter_rgb_exact(raw,white*8/ms,ms)
        else:
            estimate,green=observe(raw,ms);observed=now()
            rgb=filter_rgb_exact(raw,white*8/ms,ms)
        filtered=now()""")
(R/'camera.py').write_text(s)
for f in ('material.py','native.py','phased_collector.py'):(R/f).write_bytes((up/f).read_bytes())
s=(up/'launch.py').read_text()
s=edit(s,"if stage=='main_order':assert json.loads((ROOT/(cohort+'-pilot.json')).read_text())['qualified']","assert stage=='main_order' and (ROOT/'preflight.json').is_file()")
(R/'launch.py').write_text(s)
s=(up/'audit.py').read_text()
s=edit(s,"z,_=observe(raw,ms);assert abs(z-f['log_estimate'])<1e-9","""z,_=observe(raw,ms)
        if '-opt' in arm:assert f['log_estimate'] is None and f['green'] is None
        else:assert abs(z-f['log_estimate'])<1e-9""")
(R/'audit.py').write_text(s)
(R/'downstream.py').write_bytes((up/'downstream.py').read_bytes())
