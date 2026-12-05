"""Independently enumerate common and branch-resolved choices on the measured endpoint losses."""
from itertools import product
import json
from pathlib import Path
import numpy as np

HERE=Path(__file__).resolve().parent
def main():
    report=json.loads((HERE/"results.json").read_text())
    gains=[]
    margins=[]
    for key,scores in report["families"].items():
        with np.load(HERE/"measurements/test"/(key+".npz")) as z:
            errors=z["epe12"]
            assert np.all((errors>=0)&(errors<=2))
            assert np.all((z["held12"]>=0)&(z["held12"]<=z["valid12"]+1e-7))
            assert np.all(z["n12"]<=z["n3"]) and np.all(z["n3"]<=z["initial"][None,None,:])
            alternatives=[np.mean([errors[i,j].mean() for i,j in enumerate(v)]) for v in product(range(3),repeat=3)]
            common=min(errors[:,i,:].mean() for i in range(3))
            np.testing.assert_allclose([min(alternatives),common],[scores["seenbranch12"]["epe12"],scores["seencommon12"]["epe12"]],atol=1e-9)
            gains.append(common-min(alternatives))
            margins.append(scores["sensor12"]["epe12"]-min(alternatives))
    np.testing.assert_allclose(np.mean(gains),report["contrasts_gain"]["seenbranch12-seencommon12"]["epe12"]["effect"])
    np.testing.assert_allclose(np.mean(margins),report["contrasts_gain"]["seenbranch12-sensor12"]["epe12"]["effect"])
    (HERE/"verification.json").write_text(json.dumps(dict(families=len(gains),choices_enumerated_per_family=27,
               branch_specific_oracle=np.mean(gains),absolute_oracle_vs_sensor=np.mean(margins)),indent=2)+"\n")

if __name__=="__main__":
    main()
