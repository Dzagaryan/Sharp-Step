"""Exercise actual worker process exit before its ready handshake, using the production guard."""
import runpy
from pathlib import Path
from unittest.mock import patch
import phase_native as pn
original=pn.subprocess.Popen
def substitute(args,*a,**kw):
    if isinstance(args,list) and any(isinstance(x,str) and x.endswith('/phase_worker.py') for x in args):
        return original([args[0],'-c','raise SystemExit(17)'],*a,**kw)
    return original(args,*a,**kw)
if __name__=='__main__':
    with patch.object(pn.subprocess,'Popen',substitute):
        runpy.run_path(str(Path(__file__).with_name('phase_safe.py')),run_name='__main__')
