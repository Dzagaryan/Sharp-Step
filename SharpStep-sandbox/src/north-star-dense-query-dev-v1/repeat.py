"""Recompute each archived trajectory from its own images and world geometry."""
import sys,shutil
from pathlib import Path
import analyze as a
def run(dest):
    root=a.H;a.H=dest;dest.mkdir(parents=True,exist_ok=True)
    shutil.copyfile(root/'development.sha256',dest/'development.sha256')
    a.run('geometry')
    assert (dest/'geometry-03.json').read_bytes()==(root/'geometry-03.json').read_bytes()
    for part in 'AB':
        a.run(part)
        paths=list((dest/'scores'/part).glob('*.json'));assert len(paths)==(8 if part=='A' else 12)
        for p in paths:assert p.read_bytes()==(root/'scores'/part/p.name).read_bytes()
    print('Geometry and all 20 scores match exactly.')
if __name__=='__main__':run(Path(sys.argv[1]).resolve())
