"""Use the prospectively registered equal-slot control through the unchanged native driver."""
from pathlib import Path
import runpy,sys
D=Path(__file__).resolve().parent
path=D/'native.py'
s=path.read_text()
needle="self.delay=base.read(D/'phases.json')[self.kind]['isp_detector_ms'][1]*.001"
assert s.count(needle)==1
s=s.replace(needle,needle+"\n        if arm=='tiny-matched':self.delay=base.read(D/'phases.json')['mhc']['isp_detector_ms'][1]*.001")
exec(compile(s,str(path),'exec'),dict(__name__='__main__',__file__=str(path)))
