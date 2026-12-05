import sys
from score import CACHE,HERE,one,save

index=int(sys.argv[1])
inputs=sorted(CACHE.glob('*.npz'))
assert len(inputs)==36
(HERE/'scores').mkdir(exist_ok=True)
for path in inputs[index::2]:
    output=one(path)
    save(HERE/'scores'/(path.stem+'.json'),output)
