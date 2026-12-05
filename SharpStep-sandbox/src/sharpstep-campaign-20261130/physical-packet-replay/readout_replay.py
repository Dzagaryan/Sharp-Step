from replay import run
from common import SPEC

if __name__=='__main__':
    for k,tag in enumerate(SPEC['holdout']):
        for i,j in enumerate((145,445)):
            run(tag,'jpeg10readout',j,26+k*2+i)
