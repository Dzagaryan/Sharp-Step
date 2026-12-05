import os
import sys
from geometry import HERE,evaluate
lane=int(sys.argv[1]);lanes=int(sys.argv[2])
allfolders=sorted((HERE/'runs').iterdir())
for f in allfolders[lane::lanes]:
    if not (f/'labels.json').is_file():
        evaluate(f)
