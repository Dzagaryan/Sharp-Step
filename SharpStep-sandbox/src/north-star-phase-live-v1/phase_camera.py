"""Global-shutter center phase on the original 200 Hz physics and 50 Hz motor clocks."""
from contextlib import contextmanager
import importlib.util
import json
from pathlib import Path
import time
from unittest.mock import patch

import numpy as np

HERE=Path(__file__).resolve().parent
BASE=HERE.parent/"north-star-window-live-v1"
spec=importlib.util.spec_from_file_location("frozen_phase_window_system",BASE/"system.py")
base=importlib.util.module_from_spec(spec)
spec.loader.exec_module(base)
from active_servo import ActiveServoVision
from window_schedule import decide

PHASE={"S0":0.,"P0":0.,"S6":.006,"P6":.006}
ORIGINAL_PREPARE=ActiveServoVision.prepare_exposures


def center(index,phase):
    return (index+.5)/30+phase


def shifted_prepare(head,t):
    """Original scheduling rule with the camera phase applied to the physical center and lock."""
    while len(head.plan)<head.frame_count:
        index=len(head.plan)
        current=center(index,head.camera_phase_s)
        lock=np.floor((current-.020)*200+1e-8)/200.
        if t<lock-1e-8:
            break
        start=time.perf_counter_ns()
        exposure,reason=head.choose(lock)
        capture_cost=(time.perf_counter_ns()-start)/1e9
        service_start=max(t,head.service_free)
        commit=service_start+capture_cost
        if index==0 and reason in ("fixed","startup-fixed"):
            commit=lock
        if commit>current-.010+1e-8:
            exposure,reason=head.startup_exposure,"missed-programming-fallback"
        head.service_free=max(head.service_free,service_start+capture_cost)
        pose=None
        if head.restoration.endswith("_pre"):
            start=time.perf_counter_ns()
            pose=head.motion.predict(current,lock,mode=head.restoration_mode)
            head.service_free+=(time.perf_counter_ns()-start)/1e9
        head.plan[index]=dict(exposure_ms=exposure,center_s=current,lock_s=float(lock),commit_s=commit,
            capture_cost_ms=capture_cost*1000,selection=reason,pose=pose,pose_computed_s=head.service_free if pose is not None else None)


@contextmanager
def active_phase(seconds):
    # A single native worker owns one camera. Keep the upstream Photon maps and TileNoise preparation wrappers.
    if seconds==0:
        yield
    elif seconds==.006:
        with patch.object(ActiveServoVision,"prepare_exposures",shifted_prepare):
            yield
    else:
        raise ValueError(seconds)


class PhaseCamera(base.WindowCamera):
    def __init__(self,out,seed,assignment,switch,material,receiver):
        preview=assignment.startswith("P")
        super().__init__(out,seed,"C" if preview else "S",switch,material,receiver)
        # WindowCamera reads the exposure plan. Its superclass initializes a generic
        # scheduler to zero, so bind the requested physical phase after construction.
        self.phase_assignment=assignment
        self.camera_phase_s=PHASE[assignment]
        self.photon.camera_phase_s=self.camera_phase_s
        assert self.photon.camera_phase_s==self.camera_phase_s==PHASE[self.phase_assignment]

    def choose(self,lock):
        if not self.photon.plan:
            expected=center(0,PHASE[self.phase_assignment])
            assert self.photon.camera_phase_s==self.camera_phase_s==PHASE[self.phase_assignment]
            assert lock==np.floor((expected-.020)*200+1e-8)/200
        if self.camera_phase_s==0:
            return super().choose(lock)
        i=len(self.photon.plan)
        current=center(i,self.camera_phase_s)
        selection=decide(self.head,current,self.shutter,self.receipt)
        assert abs(selection["cutoff_s"]-lock)<1e-8
        self.choices[i]=selection
        return selection["ms"],"startup-fixed" if not selection["sensor_ready"] else self.shutter


def export_clocks(folder,phase):
    read=lambda name:json.loads((folder/name).read_text())
    w=read("wall-clock.json");cam=read("vision/camera.json")
    frames=cam["frames"];wall_frames=w["frames"];ids=np.arange(102)
    assert len(frames)==len(wall_frames)==len(ids)
    with np.load(folder/"wall-clock.npz") as z:
        clocks=z["native_time_s"];host=z["observed_host_monotonic_s"]
    stamp=lambda x:np.interp(x,clocks,host)
    def values(rows,key):
        return np.array([np.nan if r.get(key) is None else r[key] for r in rows],dtype="f8")
    preparations=[cam["preparations"][str(i)] for i in ids]
    c=values(frames,"center_s");requested=c-.020;cutoff=values(preparations,"native_lock_s")
    o=values(frames,"open_s");e=values(frames,"close_s");ms=values(frames,"exposure_ms")
    complete=values(frames,"complete_native_s")
    np.testing.assert_array_equal(c,center(ids,phase))
    np.testing.assert_array_equal(cutoff,np.floor(requested*200+1e-8)/200.)
    np.testing.assert_array_equal(o,c-ms/2000);np.testing.assert_array_equal(e,c+ms/2000)
    np.testing.assert_allclose(complete,clocks[np.searchsorted(clocks,e-1e-9)],atol=1e-9,rtol=0)
    open_wall=stamp(o);close_wall=stamp(e);centers=stamp(c);scheduled=w["epoch_monotonic_s"]+c
    np.testing.assert_array_equal(centers,values(wall_frames,"center_observed_host"))
    np.testing.assert_array_equal(scheduled,values(wall_frames,"center_scheduled_host"))
    ack=values(frames,"ack_wall_s");ages=(ack-centers)*1000
    np.testing.assert_allclose(ages,values(wall_frames,"observed_center_to_ack_ms"),atol=1e-7,rtol=0,equal_nan=True)
    # This export only reads completed, immutable records after the paced section.
    np.savez(folder/"vision/exposure-clock.npz",frame_id=ids,camera_phase_s=phase,center_native_s=c,
         open_native_s=o,close_native_s=e,exposure_ms=ms.astype('i4'),subframe_native_s=c[:,None]+base.FRACTIONS[None,:]*(ms[:,None]/1000),
         subframe_weights=np.full(24,1./24),requested_lock_native_s=requested,cutoff_native_s=cutoff,
         program_called_native_s=values(preparations,"native_called_s"),program_enter_host_s=values(preparations,"host_prepare_s"),
         maps_ready_host_s=values(preparations,"host_maps_ready_s"),capture_complete_native_s=complete,
         center_observed_host_s=centers,center_scheduled_host_s=scheduled,
         open_observed_host_s=open_wall,close_observed_host_s=close_wall,open_scheduled_host_s=w["epoch_monotonic_s"]+o,
         close_scheduled_host_s=w["epoch_monotonic_s"]+e,raw_ready_host_s=values(frames,"raw_ready_wall_monotonic_s"),
         enhanced_ready_host_s=values(frames,"enhanced_ready_wall_monotonic_s"),decision_host_s=values(frames,"decision_wall_monotonic_s"),
         publish_host_s=values(frames,"publish_before_wall_s"),published_host_s=values(frames,"publish_after_wall_s"),
         consumed_native_s=values(frames,"poll_native_s"),consumed_host_s=values(frames,"poll_wall_s"),
         ack_native_s=values(frames,"ack_native_s"),ack_host_s=ack,observed_center_to_ack_ms=ages,
         scheduled_center_to_ack_ms=values(wall_frames,"scheduled_center_to_ack_ms"),event_native_s=w["native_event_s"],
         event_observed_host_bracket_s=np.asarray(w["event_observed_host_bracket"]),epoch_host_s=w["epoch_monotonic_s"])
