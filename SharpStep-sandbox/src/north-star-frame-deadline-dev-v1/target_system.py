import json,os,sys,traceback
from unittest.mock import patch
import system
if __name__=='__main__':
    try:
        d=json.loads((system.ROOT/'target-design.json').read_text())
        with patch.dict(system.D,assignments=d['assignments']):
            system.main()
    except Exception:
        traceback.print_exc();sys.stdout.flush();sys.stderr.flush();os._exit(1)
    sys.stdout.flush();sys.stderr.flush();os._exit(0)
