"""All-channel freshness barrier on the 1 kHz recorded grids. Units below are ms."""
import argparse
import csv
import json
from itertools import product
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
SRC = HERE.parent / "north-star-native-khz-dev-v1"
CHANNELS = ("imu", "encoder", "contact")
LAGS = {"all0": (0,0,0), "all5": (5,5,5), "all20": (20,20,20)}
for k in (5,20):
    for j,name in enumerate(CHANNELS):
        LAGS[name+str(k)] = tuple(k if i==j else 0 for i in range(3))


def read_sources():
    sources = []
    for folder in sorted((SRC/"cases").glob("khz-*")):
        with np.load(folder/"physics/trajectory.npz") as z, np.load(folder/"native-clock.npz") as clk:
            t = z["time_s"]
            grid = np.arange(2801)
            np.testing.assert_allclose(1000*t,grid,atol=1e-7,rtol=0)
            np.testing.assert_array_equal(clk["relative_s"],t)
            np.testing.assert_array_equal(clk["last_measurement_s"],clk["sensor_clock_s"])
            np.testing.assert_array_equal(np.diff(clk["physics_step"]),1)
            channels = [z[key][0] for key in ("imu","joints","contacts_n")]
            assert [x.shape for x in channels] == [(2801,6),(2801,24),(2801,4)]
            sources.append(dict(case=folder.name, samples=len(t),
                                changed=[int(np.any(np.diff(x,axis=0)!=0,axis=1).sum()) for x in channels]))
    assert len(sources)==6
    return sources, grid


def get(ends, raw, periods, phases, delays, grid):
    arrivals=[]
    for period,phase,lag in zip(periods,phases,delays):
        measured=grid[phase::period]
        pos=np.searchsorted(measured,ends-1e-8)
        next_stamp=np.r_[measured.astype(float)+lag,np.inf][pos]
        arrivals.append(next_stamp)
    arrivals=np.array(arrivals)
    latest=np.max(arrivals,axis=0)
    release=np.minimum(np.maximum(latest,raw),raw+25)
    arrived=arrivals<=release+1e-8
    waited=release-raw
    assert np.all(waited>=-1e-8) and np.all(waited<=25+1e-8)
    return dict(p95_wait_ms=float(np.quantile(waited,.95,method="inverted_cdf")),
                mean_wait_ms=float(waited.mean()),timeout_frames=int((latest>raw+25+1e-8).sum()),
                all_fresh_frames=int(arrived.all(axis=0).sum()),
                **{name+"_fresh_frames":int(flag.sum()) for name,flag in zip(CHANNELS,arrived)})


def main(out):
    sources,grid=read_sources()
    rows=[]
    for hz in product((10,50,200,1000),(20,50,200),(10,50,200)):
        periods=[1000//h for h in hz]
        for phase in product(*(sorted({0,v//2}) for v in periods)):
            for exp,readout_overhead in product((8,20),(0,2,5)):
                ends=(np.arange(84)+.5)*(1000/30)+(exp+8)/2
                raw=ends+readout_overhead
                for label,delays in LAGS.items():
                    rows.append(dict(imu_hz=hz[0],encoder_hz=hz[1],contact_hz=hz[2],
                                     imu_phase_ms=phase[0],encoder_phase_ms=phase[1],contact_phase_ms=phase[2],
                                     exposure_ms=exp,raw_overhead_ms=readout_overhead,delivery=label,
                                     **get(ends,raw,periods,phase,delays,grid)))
    out.mkdir(exist_ok=True,parents=True)
    with (out/"all-profiles.csv").open("w") as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
    summary=[]
    for hz in product((10,50,200,1000),(20,50,200),(10,50,200)):
        for label in LAGS:
            data=[r for r in rows if (r['imu_hz'],r['encoder_hz'],r['contact_hz'])==hz and r['delivery']==label and r['exposure_ms']==8 and r['raw_overhead_ms']==0]
            summary.append(dict(hz=list(hz),delivery=label,phases=len(data),
                  p95_wait_range_ms=[round(fun(r['p95_wait_ms'] for r in data),6) for fun in (min,max)],
                  all_fresh_range=[fun(r['all_fresh_frames'] for r in data) for fun in (min,max)],
                  timeout_range=[fun(r['timeout_frames'] for r in data) for fun in (min,max)]))
    (out/'results.json').write_text(json.dumps(dict(sources=sources,frame_ids=84,source_clock_grids=1,
             profiles=len(rows),phase_summary=summary),indent=1)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('out',type=Path);main(p.parse_args().out)
