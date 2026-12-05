"""Finish any missing canonical scores after an interrupted offline process."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import runpy

root=Path(__file__).resolve().parent
scorer=runpy.run_path(str(root/"score.py"),run_name="registered_camera_scorer")
if __name__=="__main__":
    rows=scorer["D"]["order"]
    cpus=[25,27,29,31]
    # Register the actual scorer under an importable name for ProcessPool task serialization.
    import importlib.util
    import sys
    spec=importlib.util.spec_from_file_location("registered_camera_scorer",root/"score.py")
    mod=importlib.util.module_from_spec(spec)
    sys.modules[spec.name]=mod
    spec.loader.exec_module(mod)
    todo=[]
    for i,row in enumerate(rows):
        path=root/"scores-live"/("-".join(row)+".json")
        if path.is_file():
            v=mod.read(path)
            assert [v[k] for k in ("route","branch","arm","kind")]==row
            assert len(v["stages_ms"]["final_to_publish"])==v["acquisition"]["exact_raw"]==102
        else:
            todo.append((row,"cases",root,cpus[i%len(cpus)]))
    print(f"{len(rows)-len(todo)} prior complete records, {len(todo)} remaining",flush=True)
    with ProcessPoolExecutor(max_workers=len(cpus)) as pool:
        for _ in pool.map(mod.score_one,todo): pass
