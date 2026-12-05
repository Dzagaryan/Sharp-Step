"""Сохраняет проверенный механизм единичной дозы и реализованную половинную координату."""
from pathlib import Path
H=Path(__file__).resolve().parent
PRE=H.parent/'north-star-rsfull-clock-policy-transfer-dev-v1'
def repl(src,before,after):
    assert src.count(before)==1,before
    return src.replace(before,after)
s=(PRE/'common_clock.py').read_text()
s=repl(s,"SOURCE=RUNS/'north-star-actor-time-marker-native-dev-v1'","SOURCE=RUNS/'north-star-half-horizon-marker-dev-v1'")
(H/'common_clock.py').write_text(s)
s=(PRE/'native.py').read_text()
s=repl(s,"sys.path.insert(0,str(SOURCE))","sys.path.insert(0,str(SOURCE.parent/'north-star-actor-time-marker-native-dev-v1'))")
s=repl(s,"            if self.policy=='linear' and est['correction'][0]!=0.:\n                u=est['predicted'][0]","            assert self.policy=='half'\n            half=None if est['raw'] is None else [v+.5*x for v,x in zip(est['raw'],est['correction'],strict=True)]\n            if est['correction'][0]!=0.:\n                u=half[0]")
s=repl(s,"            row['control_uv']=est['predicted'] if self.policy=='linear' else est['raw']","            row['control_uv']=half\n        row['half_uv']=row['control_uv']")
(H/'native.py').write_text(s)
s=(PRE/'check_case.py').read_text()
s=repl(s,"                applied=pred if policy=='linear' else xy","                assert policy=='half'\n                applied=xy+.5*(pred-xy)\n                np.testing.assert_allclose(applied,a['half_uv'],rtol=0,atol=1e-6)")
(H/'check_case.py').write_text(s)
for file in ('launch.py','audits.py'):
    (H/file).write_text((PRE/file).read_text())
