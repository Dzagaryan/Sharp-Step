"""Use the actual ISP plus localizer elapsed time for availability in this simulation."""
from pathlib import Path
D=Path(__file__).resolve().parent
p=D/'native.py';s=p.read_text()
needle='ready=cen+.010+.002+.00065+self.delay'
assert s.count(needle)==1
s=s.replace(needle,"ready=cen+.010+.002+.00065+cost*.001\n        assert self.arm.endswith('-live')")
exec(compile(s,str(p),'exec'),dict(__name__='__main__',__file__=str(p)))
