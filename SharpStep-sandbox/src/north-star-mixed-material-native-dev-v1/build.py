"""Воспроизвести адаптацию двух мест фазового стенда с фиксированным хешем протокола."""
from pathlib import Path

R=Path(__file__).resolve().parent
parent=R.parent/"north-star-wide-adc-phase-live-dev-v1"


def edit(s,a,b):
    assert s.count(a)==1,a
    return s.replace(a,b)


a=(parent/"camera.py").read_text()
a=edit(a,"from event_override import detect_event,EventOverride","""from event_override import detect_event,EventOverride
sys.path.insert(0,str(RUNS/'north-star-mixed-material-rgb-dev-v1'))
from mixed import Detector as MixedDetector
""")
a=edit(a,"self.noise=ADC(route['scene_seed']", """self.mixed=MixedDetector(json.loads((RUNS/'north-star-mixed-material-rgb-dev-v1/calibration.json').read_text())['thresholds']) if arm=='M0' else None
        self.noise=ADC(route['scene_seed']""")
a=edit(a,"base_yaw=yaw;signal=detect_event(copied) if copied is not None else None","""base_yaw=yaw
        sign_start=now()
        signal=None if copied is None else self.mixed.read(i,copied)['sign'] if self.mixed is not None else detect_event(copied)
        sign_end=now()""")
a=edit(a,"dict(signal_sign=signal,","dict(sign_start_host=sign_start,sign_end_host=sign_end,signal_sign=signal,")
(R/"camera.py").write_text(a)
b=(parent/"audit.py").read_text()
b=edit(b,"from event_override import EventOverride,detect_event","from event_override import EventOverride,detect_event\nfrom mixed import Detector as MixedDetector")
b=edit(b,"override=EventOverride();hist=History(", """mixed=MixedDetector(read(RUNS/'north-star-mixed-material-rgb-dev-v1/calibration.json')['thresholds']) if arm=='M0' else None
    override=EventOverride();hist=History(""")
b=edit(b,"sig=None if idx is None else detect_event(vis['enhanced'][idx])","sig=None if idx is None else mixed.read(idx,vis['enhanced'][idx])['sign'] if mixed is not None else detect_event(vis['enhanced'][idx])")
b=edit(b,"new_material_samples=int(np.sum(times>=material['native_s']-1e-12))","new_material_samples=int(np.sum(times>=material['native_s']-1e-12)) if kind!='none' else 0")
b=edit(b,"event_correct=bool(sig_act", "negative_correct=kind=='none' and sig_act is None,event_correct=bool(sig_act")
(R/"audit.py").write_text(b)
