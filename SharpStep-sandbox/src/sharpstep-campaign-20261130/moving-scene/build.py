from pathlib import Path
import subprocess
HERE=Path(__file__).resolve().parent
src=HERE.parents[1]/'north-star-fast-turn-preview-optics-dev-v1/weighted_kernel.cpp'
text=src.read_text();old='rotations+9*i, bounds, boxes, material[i]?stop:go'
assert text.count(old)==1
p=HERE/'moving_kernel.cpp';p.write_text(text.replace(old,'rotations+9*i, bounds, boxes+18*i, material[i]?stop:go'))
subprocess.run(['g++','-O3','-mavx2','-ffp-contract=off','-std=c++17','-shared','-fPIC',str(p),'-o',str(HERE/'moving.so')],check=True)
