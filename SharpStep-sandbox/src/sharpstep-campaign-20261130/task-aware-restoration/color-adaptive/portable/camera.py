"""Budget-explicit streaming entry point and measured applicability intervals."""
import json
from functools import lru_cache
from pathlib import Path
import math
from . import filter_rgb,from_photon

def correct_frame(raw_rgb, white_electrons, *, use_local_details=True):
    """Apply the frozen calibration at a caller-specified sensor budget (read σ=3e−)."""
    budget=float(white_electrons)
    if not math.isfinite(budget) or budget<=0:
        raise ValueError('white_electrons must be a calibrated finite positive value')
    p=filter_rgb(raw_rgb,budget*8/20,20)
    return from_photon(p,budget,texture=use_local_details)

@lru_cache(maxsize=1)
def _map():
    return json.loads((Path(__file__).resolve().parent/'applicability.json').read_text())

def measured_context(white_electrons):
    """Return the measured levels bracketing this input; never interpolate a confidence bound."""
    budget=float(white_electrons)
    if not math.isfinite(budget) or budget<=0:
        raise ValueError('white_electrons must be a calibrated finite positive value')
    table=_map()['levels'];levels=sorted(map(int,table))
    lower=max((x for x in levels if x<=budget),default=None)
    upper=min((x for x in levels if x>=budget),default=None)
    return {'budget':budget,'bright_bypass':budget>=10000,'sampled_interval':[lower,upper],
            'experimental_domain':_map()['domain'],
            'measured':{v:table[str(v)] for v in (lower,upper) if v is not None}}
