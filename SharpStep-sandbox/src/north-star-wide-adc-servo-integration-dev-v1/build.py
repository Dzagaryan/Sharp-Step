from pathlib import Path
import subprocess
root=Path(__file__).resolve().parent
s=(root.parent/'north-star-light-switch-live-v1/weighted.cpp').read_text()
key='rotations+9*i, bounds, boxes,'
assert s.count(key)==1
(root/'moving.cpp').write_text(s.replace(key,'rotations+9*i, bounds, boxes+18*i,'))
subprocess.run(['g++','-O3','-mavx2','-ffp-contract=off','-std=c++17','-shared','-fPIC','moving.cpp','-o','moving.so'],cwd=root,check=True)
