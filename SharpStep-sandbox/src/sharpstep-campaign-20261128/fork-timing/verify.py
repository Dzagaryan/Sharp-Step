"""Verify the paired timing result directly from measured branches and signed native packets."""
from itertools import product
import json
from pathlib import Path
import numpy as np

from fork_capture import BRANCHES,families,motion,write_json

HERE=Path(__file__).resolve().parent
def main():
    result=json.loads((HERE/"results.json").read_text())
    decisions=json.loads((HERE/"decisions.json").read_text())
    eligible,strict=0,0
    for family,group in families("test").items():
        with np.load(HERE/"measurements/test"/(family+".npz")) as z:
            count=z["correct"]
            feasible=[np.mean([count[b,j].mean() for b,j in enumerate(times)]) for times in product(range(3), repeat=3)]
            common=[count[:,j].mean() for j in range(3)]
            oracle_gain=max(feasible)-max(common)
            assert abs(oracle_gain-(result["families"][family]["seen_branch"]["correct"]-
                                    result["families"][family]["seen_common"]["correct"]))<1e-9
            strict+=int(np.sum(np.all(count[:,0].mean(1)[:,None]>count[:,1:].mean(2),axis=1)))
            assert np.all(count<=z["visible"]) and np.all(count<=z["accepted"])
            assert np.all(z["visible"]<=z["initial"][None,None,:])
        base=[]
        for branch in BRANCHES:
            directory,_=group[branch]
            rec=motion.packet(directory)
            b=rec["packet"]["apply_sim_s"]
            assert rec["sim_s"]<=b-.005
            seq=motion.load_streams(directory/"physics/trajectory.npz",0)
            cutoff=seq["time_s"]<=b-.005
            history=np.column_stack([seq[k][cutoff] for k in ("imu","joints","contacts_n")])
            base.append(history)
            eligible+=1
        for h in base[1:]:
            np.testing.assert_array_equal(h,base[0])
        np.testing.assert_array_equal(decisions[family]["sensor"],decisions[family]["command"])
    write_json(HERE/"verification.json",dict(signed_receipts=eligible,strictly_best_early_branches=strict,
               exhaustively_enumerated_schedules_per_family=27,test_families=len(decisions)))

if __name__=="__main__":
    main()
