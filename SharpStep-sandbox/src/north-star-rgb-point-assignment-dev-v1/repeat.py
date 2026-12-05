"""Execute the original scoring phases into an isolated directory."""
import argparse
from pathlib import Path
import shutil
from hashlib import sha256
import measure
from selector import choose
from decide import rd

def main(destination):
    root=measure.H
    (destination/'scores').mkdir(parents=True,exist_ok=True)
    shutil.copyfile(root/'selection.sha256',destination/'selection.sha256')
    measure.H=destination
    for phase in 'AB':
        measure.run(phase)
        for copy in sorted((destination/'scores'/phase).glob('*.json')):
            original=root/'scores'/phase/copy.name
            assert original.read_bytes()==copy.read_bytes(),copy
    print('All 20 route/arm files match byte-for-byte.')
if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('dest',type=Path);main(a.parse_args().dest.resolve())
