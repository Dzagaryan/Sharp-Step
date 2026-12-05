"""Recorded direct optical receiver in the separate FPx paced experiment, from control tick zero."""
import hashlib
import json
from pathlib import Path
import numpy as np
import model as m

FAMILY=m.RUNS/"north-star-fast-modalities-dev-v1"
out={}
for folder in sorted((FAMILY/"cases").glob("*-FPx-*")):
    ing=m.read(folder/"vision/optical-ingress.json")
    assert ing["arm"]=="C"
    r=ing["signals"]["target"]
    with np.load(folder/"actual-actions.npz") as z:
        t=z["applied_s"];u=z["processed_joint_targets_12"].astype("f4")
        assert np.isfinite(u).all() and u.shape==(174,12)
        np.testing.assert_allclose(t,np.arange(len(t))/50,atol=1e-8,rtol=0)
        np.testing.assert_allclose(t,r["t"],atol=1e-8,rtol=0)
        np.testing.assert_allclose(t,r["arrived"],atol=1e-8,rtol=0)
        assert hashlib.sha256(np.ascontiguousarray(u)).hexdigest()==r["sha256"]
        assert np.all(z["issued_host_monotonic_s"]<=z["applied_host_monotonic_s"])
        out[folder.name]=dict(first_sim_s=float(t[0]),last_sim_s=float(t[-1]),targets=len(t),target_sha=r["sha256"],
                              optical_log_sha=m.sha(folder/"vision/optical-ingress.json"),actual_actuator_sha=m.sha(folder/"actual-actions.npz"))
assert len(out)==4
m.save(m.ROOT/"external-copy-witness.json",out)
