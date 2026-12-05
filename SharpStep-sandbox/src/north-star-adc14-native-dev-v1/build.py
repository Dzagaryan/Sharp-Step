from pathlib import Path
import subprocess
R=Path(__file__).resolve().parent
s=(R.parent/'north-star-shot-readout-dev-v1/shot.cpp').read_text()
a='uint8_t* raw, int64_t* counts';assert s.count(a)==1;s=s.replace(a,'uint16_t* raw, int64_t* counts')
a='const double observed=(k+read[i])/photons;\n        raw[i]=static_cast<uint8_t>(std::nearbyint(std::clamp(observed,0.,1.)*255.));'
assert s.count(a)==1;s=s.replace(a,'const double observed=std::min<double>(k,16383.)+read[i];\n        raw[i]=static_cast<uint16_t>(std::nearbyint(std::clamp(observed,0.,16383.)));')
(R/'adc_shot.cpp').write_text(s)
subprocess.run(['g++','-O3','-ffp-contract=off','-std=c++17','-fPIC','-shared',str(R/'adc_shot.cpp'),'-o',str(R/'adc_shot.so')],check=True)
