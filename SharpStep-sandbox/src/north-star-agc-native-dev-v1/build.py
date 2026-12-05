from pathlib import Path
import subprocess
R=Path(__file__).resolve().parent
src=(R.parent/'north-star-shot-readout-dev-v1/shot.cpp').read_text()
old='size_t n_draws, double photons, const double* log_factorials,'
assert src.count(old)==1;src=src.replace(old,'size_t n_draws, double photons, double white, const double* log_factorials,')
old='const double observed=(k+read[i])/photons;'
assert src.count(old)==1;src=src.replace(old,'const double well=std::min<double>(k,16383.);\n        const double observed=std::clamp(well+read[i],0.,16383.)/white;')
(R/'agc_shot.cpp').write_text(src)
subprocess.run(['g++','-O3','-ffp-contract=off','-std=c++17','-fPIC','-shared',str(R/'agc_shot.cpp'),'-o',str(R/'agc_shot.so')],check=True)
