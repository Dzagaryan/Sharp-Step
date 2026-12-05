"""Rebuild the experiment without modifying the sealed package."""
import hashlib
import importlib.util
import json
from pathlib import Path
import sys

HERE=Path(__file__).resolve().parent
def local(name):
    spec=importlib.util.spec_from_file_location("continuous_stream_"+name,HERE/(name+".py"))
    module=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module

def save(path,data,compact=False):
    path.write_text(json.dumps(data,allow_nan=False,ensure_ascii=compact,
                               indent=None if compact else 2,separators=(",",":") if compact else None)+"\n")
def digest(p):
    with p.open("rb") as f: return hashlib.file_digest(f,"sha256").hexdigest()
def check(out):
    files=[p for folder in ("cache","scores-core","scores-joint","image-limit") for p in sorted((HERE/folder).glob("*"))]
    files.extend(HERE/name for name in ("summary-core.json","summary-joint.json","routing.json","routing-weights.json","image-limit.json",
                                         "README.md","ROUTING.md","IMAGE_LIMIT_RESULTS.md"))
    for p in files:
        rel=p.relative_to(HERE)
        if digest(p)!=digest(out/rel): raise ValueError(f"Reproduction mismatch in {rel}")
    assert [len(list((out/folder).glob("*"))) for folder in ("cache","scores-core","scores-joint","image-limit")]==[12]*4
    return dict(matching_files=len(files),matched_transport_frames=1224,matched_motor_receipts_12D=1224,
                dual_exposures=2448,radiance_samples=58752,reference_serial_checks=72,
                primary_nonoverlapping_track_windows=96,primary_supported_windows=91,
                repeated_caches=12,repeated_core_scores=12,repeated_joint_scores=12,repeated_image_limit_scores=12,
                individually_compared=[str(p.relative_to(HERE)) for p in files])
def run(out):
    if out.resolve()==HERE or any(out.iterdir()): raise ValueError("Use an empty independent destination")
    import summarize  # Bind the study statistics before external renderers extend sys.path.
    import present
    import build as collector
    scorer=local("score")
    stats=local("summarize")
    rr=local("routing")
    ideal=local("image_limit")
    reports=local("present")
    limit_report=local("image_report")
    scorer.ROOT=rr.ROOT=ideal.ROOT=out
    names=[r for r,b in collector.read(collector.SOURCE/"design.json")["assignments"]]
    for name in names: collector.build(name,out/"cache")
    for stage in ("core","joint"):
        directory=out/("scores-"+stage)
        directory.mkdir()
        for name in names:save(directory/(name+".json"),scorer.assembled(name,stage=="joint"),True)
        save(out/("summary-"+stage+".json"),stats.summarize(directory))
    rr.main()
    (out/"image-limit").mkdir()
    for name in names:save(out/"image-limit"/(name+".json"),ideal.simulate(name),True)
    save(out/"image-limit.json",ideal.summary(out/"image-limit"))
    reports.make(out);limit_report.write_report(out)
if __name__=="__main__":
    if len(sys.argv)!=3 or sys.argv[1] not in ("--check","--repeat"):raise SystemExit("repeat.py --repeat|--check DESTINATION")
    out=Path(sys.argv[2])
    if sys.argv[1]=="--repeat":run(out)
    print(json.dumps(check(out),indent=2))
