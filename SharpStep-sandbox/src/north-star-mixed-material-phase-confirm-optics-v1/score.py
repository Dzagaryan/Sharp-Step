import importlib.util,sys
from pathlib import Path
R=Path(__file__).resolve().parent
BASE=R.parent/'north-star-mixed-material-native-optics-dev-v1'
s=importlib.util.spec_from_file_location('fixed_sensor_comparison',BASE/'score.py');impl=importlib.util.module_from_spec(s);s.loader.exec_module(impl)
impl.R=R;impl.LIVE=R.parent/'north-star-mixed-material-phase-confirm-v1'
if __name__=='__main__':
    assert (impl.LIVE/'station-released-utc.txt').is_file()
    design=impl.read(impl.LIVE/'design.json');assert len(design['assignments'])==80
    impl.run(*sys.argv[1:])
