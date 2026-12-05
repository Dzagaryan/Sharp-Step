"""Package the previously verified project functions with their original implementations."""
import ast
from pathlib import Path
import shutil
HERE=Path(__file__).resolve().parent;BASE=HERE.parent;RUNS=BASE.parents[1];ROOT=RUNS.parent
def functions(src,names):
    text=src.read_text();lines=text.splitlines(True);out=[]
    for item in ast.parse(text).body:
        if getattr(item,'name','') not in names:continue
        first=min([item.lineno]+[d.lineno for d in item.decorator_list])
        out.append(''.join(lines[first-1:item.end_lineno]))
    return '\n\n'.join(out)
def main():
    tagged='"""Extracted from the project and archived published implementation by build_sources.py."""\n'
    pub=RUNS/'go2-published-baselines.uqFOEQkd'
    old=RUNS/'trajectory-wiener-cnn-v1/experiment.py'
    p='import h5py\nimport numpy as np\nimport torch\nfrom torch import nn\nfrom torch.nn import functional as F\nfrom types import SimpleNamespace\nWIDTH=192\nFOCAL_PX=138.\n'
    p+=functions(pub/'DeepGyro/preprocess/utils.py',('computeRotations','computeBlurfield')).replace('np.float_','np.float64').replace('dtype=np.float)','dtype=float)')
    p+='\n\ndef gyro_helpers():\n    return SimpleNamespace(computeRotations=computeRotations,computeBlurfield=computeBlurfield)\n\n'
    p+=functions(pub/'published.py',('DeepGyro','imu_at','camera_matrix','gyro_maps'))
    (HERE/'deepgyro_ref.py').write_text(tagged+p+'\n')
    q='import numpy as np\nimport torch\nfrom torch import nn\nfrom scipy.spatial.transform import Rotation\nSIZE,CORE,MARGIN=48,32,8\n'
    (HERE/'firstblind_ref.py').write_text(tagged+q+functions(old,('Restorer','paths','restore','inputs'))+'\n')
    shutil.copyfile(BASE/'model.py',HERE/'student_model.py')
    shutil.copyfile(ROOT/'control_gs/photon_restore.py',HERE/'photon_filter.py')
    shutil.copyfile(BASE.parent/'photon-first/first_blind.pt',HERE/'first_blind.pt')
if __name__=='__main__':main()
