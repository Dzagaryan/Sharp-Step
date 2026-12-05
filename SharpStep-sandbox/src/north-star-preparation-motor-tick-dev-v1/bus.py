"""Две независимые доставки плана, с записью точных байтов."""
import json,os,time,hashlib
class PlanBus:
    def __init__(self,schedule):
        self.schedule=list(schedule);self.sent=[];self.received={'motor':[],'observer':[]}
        self.channels={key:os.pipe2(os.O_NONBLOCK|os.O_CLOEXEC) for key in self.received}
    def advance(self,t):
        for key,(rd,wr) in self.channels.items():
            try:chunk=os.read(rd,65536)
            except BlockingIOError:continue
            stamp=time.monotonic()
            for encoded in chunk.splitlines(keepends=True):
                p=json.loads(encoded)
                self.received[key].append(dict(**p,received_native=t,received_host=stamp,sha=hashlib.sha256(encoded).hexdigest()))
        while len(self.sent)<len(self.schedule) and self.schedule[len(self.sent)]['issue']<=t+1e-10:
            p=self.schedule[len(self.sent)];encoded=(json.dumps(p,separators=(',',':'))+'\n').encode()
            start=time.monotonic()
            for rd,wr in self.channels.values():assert os.write(wr,encoded)==len(encoded)
            self.sent.append(dict(seq=p['seq'],native=t,start=start,end=time.monotonic(),hex=encoded.hex(),sha=hashlib.sha256(encoded).hexdigest()))
    def close(self):
        for pair in self.channels.values():
            for fd in pair:os.close(fd)
