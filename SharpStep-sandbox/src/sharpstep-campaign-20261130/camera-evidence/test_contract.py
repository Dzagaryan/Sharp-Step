"""Numerical checks of phase, boundary and tolerance logic. No acquisition or simulated image."""
import json
from pathlib import Path
import numpy as np
from field_contract import PHASES,crop_rggb,pair_diagnostics,validate_pixels,verified_unpack,levels
def fails(fn,*args):
    try:fn(*args)
    except ValueError:return
    raise AssertionError("invalid input accepted")
tested=[]
# This is an array of addresses to test all parities, not a camera image.
addresses=np.arange(20*20,dtype=np.uint16).reshape(20,20)
for phase,offset in PHASES.items():
    for x in (2,3):
        for y in (4,5):
            crop,(xx,yy)=crop_rggb(addresses,phase,x,y,8,6)
            assert (yy%2,xx%2)==offset and crop[0,0]==addresses[yy,xx]
tested+=["16 distinct input-origin/CFA phase combinations"]
u=np.array([[0,15],[31,63]],np.uint16)
assert validate_pixels(u,"RGGB",10) is u
fails(validate_pixels,np.ones((3,4,3),'u1'),"RGGB",8)
fails(validate_pixels,np.array([[0,0],[0,1024]],'u2'),"RGGB",10)
m=dict(black_dn=[0,15,31,63],white_dn=1023,bits=10,analog_gain=1,electrons_per_dn=1)
assert np.all(levels(m,u)==0)
fails(levels,{**m,"white_dn":0},u)
tested+=["ADC depth, channel count, native black/white by site"]
# Pure arithmetic examples of common pulse/row semantics at a full epoch timestamp.
common=dict(session="arithmetic",pulse_id=1,clock="A",height=1000,edge_row="first_physical_row",
            readout_direction="top_down",row_period_ns=0)
start=1790000000000000000
long=dict(common,serial="input",native_sha256="A",exposure_rise_ns=start,exposure_fall_ns=start+20_000_000,measured_exposure_ms=20)
ref=dict(common,serial="reference",native_sha256="B",exposure_rise_ns=start+9_750_000,exposure_fall_ns=start+10_250_000,measured_exposure_ms=.5)
cal=dict(verified_clock="A",matched_row_geometry=True,sync_bound_ms=.02,speed95_px_s=300,
         registration_px=.1,gray_error_frac=.009,reference_noise_ratio=.04)
assert not pair_diagnostics(long,ref,cal)["failures"]
assert "skew_ms" in pair_diagnostics(long,{**ref,"exposure_rise_ns":start,"exposure_fall_ns":start+500000},cal)["failures"]
assert "skew_ms" in pair_diagnostics({**long,"row_period_ns":25000},ref,cal)["failures"]
assert "gray_error_frac" in pair_diagnostics(long,ref,{**cal,"gray_error_frac":.02})["failures"]
fails(pair_diagnostics,long,{**ref,"pulse_id":2},cal)
fails(pair_diagnostics,long,ref,{**cal,"reference_noise_ratio":-1})
tested+=["arithmetic 20/0.5ms centre, shifted trigger, rolling row, brightness, pulse mismatch"]
# Actual binary TIFF supplied by a library; it must never impersonate a native CFA acquisition.
from skimage import data
f=Path(data.data_dir)/"multipage.tif"
if not f.exists():
    import skimage
    f=Path(skimage.__file__).parent/"data/multipage.tif"
fails(verified_unpack,dict(native_format="tiff_cfa",native_ifd=0,cfa="RGGB"),f.read_bytes(),b"",addresses)
tested+=["real non-CFA TIFF denied"]
print(json.dumps(dict(kind="unit checks only",passed=tested),indent=2))
