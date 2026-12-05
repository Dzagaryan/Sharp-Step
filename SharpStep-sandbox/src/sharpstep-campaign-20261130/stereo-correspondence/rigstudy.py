from pathlib import Path
import sys
HERE=Path(__file__).resolve().parent
BASE=HERE.parent
PRIOR=BASE/'stereo-restoration-pose'
sys.path.insert(0,str(PRIOR))
from common import reference,optics,K,RIG,geometry,FLU_FROM_OPTICAL,BASELINE,module,neural,gray,read,write,build,sequence
previous=module('previous_stereo_scorer',PRIOR/'score.py')
from pose import sixdof,initialize
SOURCE={'dev':BASE/'causal-frame-fusion/independent','fresh':BASE/'restoration-confirm'}
IMAGES=('20-motion','20-video','20-bm3d_four','12-recursive','20-single','sharp')
def design(stage):
    clips=read(SOURCE[stage]/'design.json')['clips']
    return clips[30:45] if stage=='dev' else clips[30:90]
