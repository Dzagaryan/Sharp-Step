"""Recover the prefix before the repeated native reset without altering the actor or its schedule."""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
PREFIX = HERE/"prefix"
sys.path.insert(0, str(HERE.parents[2]/"control_gs"))
from motions import CORPUS, ISAAC, base_meta, read, replay_physics, run_isaac, write_clip

def main():
    PREFIX.mkdir(exist_ok=True)
    design = read(HERE/"design.json")
    spec = next(c for c in design["clips"] if c["clip_id"] == "34")
    stop = 286
    duration = stop/design["control_hz"]-design["warmup_s"]
    source = (CORPUS/"motion/provenance/record_corpus.py").read_text()
    for a,b in (("for step in range(steps):", f"for step in range({stop}):"),
                ("ticks = np.arange(warm, steps * decimation + 1)", f"ticks = np.arange(warm, {stop} * decimation + 1)")):
        assert source.count(a) == 1
        source = source.replace(a, b)
    recorder = PREFIX/"record_prefix.py"
    recorder.write_text(source)
    raw = run_isaac(HERE/"design.json", "34", Path("/tmp/sharpstep-area-noise-34-prefix"), ISAAC, recorder)
    data, details = replay_physics(raw/"trajectory.npz", read(raw/"metadata.json"), 0, 0., duration)
    data["reference_s"] = data["reference_s"][data["reference_s"]+.01 <= data["time_s"][-1]]
    samples = [i for i in design["frame_ids"] if i < len(data["reference_s"]) and
               data["reference_s"][i]+.01 <= data["time_s"][-1]]
    assert samples == list(range(5,106,10))
    details.update(base_meta("34",spec["seed"],spec["surface"],spec["profile"]))
    details.update(censoring="Repeated native reset at step 287; retained fully completed prefix.",
                   original_assignments=15, accessible_assignments=len(samples), scene_seed=spec["scene_seed"],
                   initial_pose=spec["initial_pose"], command_waypoints=spec["command_waypoints"])
    write_clip(PREFIX/"motion", data, details)
    (PREFIX/"design.json").write_text(json.dumps(dict(design, clips=[spec], frame_ids=samples), indent=2)+"\n")
    for name, origin in (("first-reset", "sharpstep-area-noise-20261128-1"),("repeat-reset","sharpstep-area-noise-repeat34")):
        log = Path("/tmp")/origin/f"seed-{spec['seed']}.log"
        if log.exists():
            selected = [line for line in log.read_text().splitlines() if "Unexpected reset at simulator step" in line]
            assert any("287" in line for line in selected)
            (PREFIX/f"{name}.txt").write_text("\n".join(selected)+"\n")

if __name__ == "__main__":
    main()
