from pathlib import Path
import json,sys,importlib.util,hashlib
H=Path(__file__).resolve().parent;B=H.parent;P=H.parents[2];RUN=P/'runs';DEV=B/'causal-frame-fusion/independent';NEW=H/'native'
def module(name,p):
 spec=importlib.util.spec_from_file_location(name,p);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m
def read(p):return json.loads(p.read_text())
def write(p,v):
 p.parent.mkdir(parents=True,exist_ok=True);tmp=p.with_suffix('.tmp');tmp.write_text(json.dumps(v,indent=1,allow_nan=False)+'\n');tmp.replace(p)
def digest(p):
 with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
