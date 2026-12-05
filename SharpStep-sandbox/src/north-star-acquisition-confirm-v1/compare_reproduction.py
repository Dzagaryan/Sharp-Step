"""Store persistent independent-vs-canonical output witnesses after the full re-render."""
from pathlib import Path
from hashlib import sha256
import json
ROOT=Path(__file__).resolve().parent
repeated=Path((ROOT/"repeated-directory.txt").read_text().strip())
checked={}
for folder,expected in (("scores-clock",144),("scores-live",96)):
    paths=sorted((ROOT/folder).glob("*.json"))
    names=[p.name for p in paths]
    assert len(paths)==expected and names==sorted(p.name for p in (repeated/folder).glob("*.json"))
    digests=[]
    for path in paths:
        a=path.read_bytes();b=(repeated/folder/path.name).read_bytes()
        assert a==b,path.name
        digests.append((sha256(a).hexdigest(),path.name))
    checked[folder]=dict(count=len(digests),sha256_of_ordered_file_hashes=sha256(json.dumps(digests).encode()).hexdigest())
a=(ROOT/"results.json").read_bytes();b=(repeated/"results.json").read_bytes()
assert a==b
checked["results"]=dict(bytes=len(a),sha256=sha256(a).hexdigest())
checked["independent_cores"]=[26,28,30]
checked["reference_cores"]=[25,27,29,31]
(ROOT/"reproduction.json").write_text(json.dumps(checked,indent=2)+"\n")
