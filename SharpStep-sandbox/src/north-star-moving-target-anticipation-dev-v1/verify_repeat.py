import importlib.util,json
from pathlib import Path
ROOT=Path(__file__).resolve().parent
p=ROOT.parent/'north-star-moving-target-wide-dev-v1/verify_repeat.py'
s=importlib.util.spec_from_file_location('native_repeat_math',p);old=importlib.util.module_from_spec(s);s.loader.exec_module(old)
tag='anticipate-01-C';a=ROOT/'cases'/tag;b=ROOT/'repeat'/tag
e=old.compare(a,b)
assert (a/'policy-logs.json').read_bytes()==(b/'policy-logs.json').read_bytes()
e['all_121_policy_evaluations_equal']=True
(ROOT/'replication.json').write_text(json.dumps(e,indent=2)+'\n')
