"""Verify the evidence cited by the follow-up and count distinct completed executions."""
import hashlib
import json
import re
import subprocess
from pathlib import Path

HERE = Path(__file__).resolve().parent
RUNS = HERE.parent
ROOT = RUNS.parent
REPORT = ROOT/"FOUR_STAGE_MOTOR_PROGRESS.md"
PACKAGES = {
    "motor-budget-v1":"completed",
    "early-twist-v1":"completed",
    "command-hold-v1":"completed",
    "row-ready-bench-v1":"completed",
    "subframe-ready-v1":"completed",
    "pre-post-cross-v1":"outputs",
    "fixed-phase-live-v1":"results",
    "fixed10-confirm-v1":"results",
    "row-ready-live-v1":"completed",
    "row-deadline-phase-v1":"results",
    "subframe-live-v1":"completed",
    "command-hold-live-v1":"completed",
    "causal-deadline-pilot-v1":"outputs",
    "causal-deadline-target-v1":"outputs",
    "command-model-v2":"artifacts",
    "command-rates-v2":"completed",
    "command-model-native-v1":"completed",
    "adaptive-command-slow-live-v1":"results",
    "command-matched-slow-v1":"artifacts",
}


def package(key):
    return RUNS/("four-stage-"+key)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    files = [REPORT,HERE/"verify.py",package("overview-v1")/"acceptance.json"]
    seen = set()
    counts = {}
    for key,label in PACKAGES.items():
        folder = package(key)
        manifest = folder/(label+".sha256")
        subprocess.run(["sha256sum","--quiet","--check",manifest.name],cwd=folder,check=True)
        files.append(manifest)
        casefolder = folder/"cases"
        if casefolder.is_dir():
            done = {p.resolve() for p in casefolder.glob("*/finished.txt")}
            counts[key] = dict(assigned=len(done), new_executions=len(done-seen))
            seen.update(done)
        for link in re.findall(r'\]\(([^)]+)\)', (folder/"README.md").read_text()):
            if "://" not in link and not link.startswith("#"):
                assert (folder/link.split("#")[0]).exists(), (key, link)
    for link in re.findall(r'\]\(([^)]+)\)',REPORT.read_text()):
        assert (ROOT/link.split("#")[0]).exists(), link
    tech = {p.resolve() for p in (package("command-hold-live-v1")/"technical-repeat").glob("*/finished.txt")}
    assert not seen & tech
    assert len(seen)==181 and len(tech)==3
    source = json.loads((package("overview-v1")/"acceptance.json").read_text())
    fixed = json.loads((package("fixed10-confirm-v1")/"results.json").read_text())
    sweep = json.loads((package("command-rates-v2")/"results.json").read_text())["pairs"]
    model = json.loads((package("command-model-v2")/"TEST.json").read_text())
    adaptive = json.loads((package("adaptive-command-slow-live-v1")/"results.json").read_text())
    matched_file = package("command-matched-slow-v1")/"results.json"
    matched = json.loads(matched_file.read_text())
    files.append(matched_file)
    acceptance = dict(previous_primary_native_runs=source["total_primary_native_runs"],
            followup_completed_distinct_executions=len(seen), technical_repeats=len(tech), series=counts,
            command_net_vs_old_adaptive_open_test=model["paired"]["mlp30"]["adaptive"]["old"],
            open_test_sweep=dict(profiles=len(sweep), contrasts=sum(map(len,sweep.values())),
                                 joint_passes=sum(x["joint"] for pairs in sweep.values() for x in pairs.values())),
            fixed10_confirm=dict(starts=fixed["n"],intervals=fixed["intervals"],bounds=fixed["bounds"]),
            prospective_command_net_slow=adaptive["groups"],
            matched_POST_on_slow_sensor_paths={s:matched[s]["paired"]["A-MLP minus source"] for s in ["B-gyro","V-gyro"]},
            project_claim_confirmed=False,
            study_level="Isaac/Go2 simulation")
    out = HERE/"acceptance.json"
    out.write_text(json.dumps(acceptance,ensure_ascii=False,indent=2)+"\n")
    files.append(out)
    (HERE/"evidence.sha256").write_text("".join(f"{digest(p)}  {p.relative_to(ROOT)}\n" for p in files))


if __name__=="__main__":
    main()
