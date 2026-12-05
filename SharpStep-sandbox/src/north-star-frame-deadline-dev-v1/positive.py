"""One sensitivity control at the historically designated steering probe."""
import sys
from pathlib import Path
from unittest.mock import patch

import system
Base=system.Branch

class Sensitivity(Base):
    def __init__(self,out,probe,arm):
        assert (probe,arm)==(119,'positive')
        super().__init__(out,probe,'base')
    def steer(self,t,base_yaw):
        value=super().steer(t,base_yaw)
        k=round(t*50)
        if self.fork<=k<self.fork+10:
            value=.5
            self.calls[k]['applied_yaw']=value
            self.calls[k]['positive_hold']=True
        return value

if __name__=='__main__':
    import os,traceback
    try:
        with patch.object(system,'Branch',Sensitivity),patch.dict(system.D,assignments=[[119,'positive']]),patch.object(sys,'argv',['positive.py','119','positive']):
            system.main()
    except Exception:
        traceback.print_exc();sys.stdout.flush();sys.stderr.flush();os._exit(1)
    sys.stdout.flush();sys.stderr.flush();os._exit(0)
