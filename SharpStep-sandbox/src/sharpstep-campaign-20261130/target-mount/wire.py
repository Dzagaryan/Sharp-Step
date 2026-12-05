"""Local anonymous pipes with fixed-size, atomic control records. No driver."""
import multiprocessing as mp
import os,struct,time
import numpy as np
HEADER=struct.Struct('<4sIIIdQ');ACK=struct.Struct('<IQ')
def receiver(fd,reply):
    while True:
        b=os.read(fd,512)
        if b==b'END':break
        arrival=time.perf_counter_ns()
        assert len(b)==HEADER.size+64
        magic,seq,frame,profile,cut,budget=HEADER.unpack_from(b)
        commands=np.frombuffer(b,dtype='<f4',count=16,offset=HEADER.size)
        assert magic==b'SSPT' and np.isfinite(commands).all() and np.abs(commands).max()<3.1417
        assert os.write(reply,ACK.pack(seq,arrival))==ACK.size
class Link:
    def __init__(self):
        rd,self.send_fd=os.pipe();self.recv_fd,wr=os.pipe()
        self.proc=mp.get_context('fork').Process(target=receiver,args=(rd,wr));self.proc.start();os.close(rd);os.close(wr);self.seq=0
    def send(self,start,frame,profile,cut,commands):
        self.seq+=1;b=HEADER.pack(b'SSPT',self.seq,frame,profile,cut,start+5_000_000)+commands.astype('<f4').tobytes()
        assert os.write(self.send_fd,b)==len(b);key,at=ACK.unpack(os.read(self.recv_fd,ACK.size));assert key==self.seq
        return (at-start)*1e-6
    def close(self):
        os.write(self.send_fd,b'END');os.close(self.send_fd);os.close(self.recv_fd);self.proc.join();assert self.proc.exitcode==0
