"""Fail open to already measured Photon if the optional child exits."""
import argparse
import json
import os
from pathlib import Path
import select
import sys
import time
import traceback
from unittest.mock import patch
import phase_native as pn
import native

class Guard(pn.Worker):
    def __init__(self):
        self.error=None;self.failed_at=None;self.setup={};self.busy=None
        try:
            super().__init__()
        except (OSError,ValueError,AssertionError,TimeoutError) as e:
            self.disable(e)
    def cleanup(self):
        proc=getattr(self,'proc',None)
        if proc is not None and proc.poll() is None:
            proc.terminate()
            try:proc.wait(timeout=2)
            except pn.subprocess.TimeoutExpired:
                proc.kill();proc.wait()
        for key in ('rx','file'):
            f=getattr(self,key,None)
            if f is not None and not f.closed:f.close()
        fd=getattr(self,'tx',None)
        if fd is not None:
            try:os.close(fd)
            except OSError:pass
            self.tx=None
    def disable(self,e):
        self.failed_at=time.perf_counter_ns()
        self.error=f'{type(e).__name__} {e}'
        self.setup['disabled_reason']=self.error
        self.setup['disabled_host_ns']=self.failed_at
        self.busy=-1
        self.cleanup()
    def read(self,wait=False):
        if self.error:return None
        try:
            if wait and self.busy is not None and not select.select([self.rx],[],[],.25)[0]:
                return None
            if self.proc.poll() is not None:
                raise BrokenPipeError(f'optional child exited {self.proc.returncode}')
            return super().read(wait=False)
        except (OSError,ValueError,AssertionError) as e:
            self.disable(e);return None
    def send(self,i,*args):
        if self.error:return
        try:
            super().send(i,*args)
            if os.getenv('SHARPSTEP_TEST_WORKER_EXIT')=='1' and i==3:
                self.proc.terminate()
        except (OSError,ValueError) as e:self.disable(e)
    def close(self):
        if self.error:return
        try:
            os.write(self.tx,b'{"close":true}\n')
            try:self.proc.wait(timeout=.5)
            except pn.subprocess.TimeoutExpired:pass
        except OSError:pass
        finally:self.cleanup()
def variant():
    class Safe(pn.arm('Phase')):
        def finish(self):
            super().finish()
            p=self.output/'arbitration.json';doc=json.loads(p.read_text())
            stamp=self.sender.failed_at
            if stamp is not None:
                for a in doc['frames']:
                    if a['foreground_start_ns']>=stamp and a['submit']=='worker busy':
                        a['submit']=a['selection_reason']='worker unavailable'
            p.write_text(json.dumps(doc,indent=2,allow_nan=False)+'\n')
    return Safe

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--mode',default='Phase');p.add_argument('--output',required=True,type=Path)
    p.add_argument('--design',type=Path,default=native.PREV/'design.json');p.add_argument('--clip',default='01')
    p.add_argument('--arm',default='fixed20-photon');p.add_argument('--assets',type=Path,default=native.ROOT/'assets/go2-rough')
    args=p.parse_args()
    try:
        with patch.object(pn,'Worker',Guard),patch.object(native.live.photon_servo,'PhotonServo',variant()):
            launcher=native.live.native_servo.run(args)
    except BaseException:
        traceback.print_exc();sys.stdout.flush();sys.stderr.flush();os._exit(1)
    sys.stdout.flush();os._exit(0)
