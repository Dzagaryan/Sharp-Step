from pathlib import Path
import subprocess
root=Path(__file__).resolve().parent
code=(root.parent/"north-star-radiance-readout-dev-v1/strip_kernel.cpp").read_text()
for a,b in [
    ("int tile,double* summed){","int tile,double* summed,double rate_ratio){"),
    ("+=static_cast<double>(channels[k][j]);","+=rate_ratio*static_cast<double>(channels[k][j]);"),
    ("material[i]?stop:go, tile, summed);","(material[i]&1)?stop:go, tile, summed, (material[i]&2)?100.0:((material[i]&4)?0.01:1.0));")]:
    assert code.count(a)==1
    code=code.replace(a,b)
(root/"weighted.cpp").write_text(code)
subprocess.run(["g++","-O3","-mavx2","-ffp-contract=off","-std=c++17","-shared","-fPIC",str(root/"weighted.cpp"),"-o",str(root/"weighted.so")],check=True)
