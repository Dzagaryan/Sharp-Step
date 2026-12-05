"""One local consumer timestamps two independent full-RGB pipes; only completed buffers are acknowledged."""
import multiprocessing as mp
import os
import select
import struct
import time
import zlib

SIZE = 384*216*3
HEADER = struct.Struct('<q')
ACK = struct.Struct('<qQI')


def exact(fd,buffer):
    view = memoryview(buffer).cast('B')
    while len(view):
        n = os.readv(fd,[view])
        if n==0:
            return False
        view=view[n:]
    return True


def write(fd,buffer):
    out=memoryview(buffer).cast('B')
    while len(out):
        out=out[os.write(fd,out):]


def consume(readers,writers,acks,returns):
    for fd in [*writers,*returns]:
        os.close(fd)
    channels=dict(zip(readers,acks))
    header=bytearray(HEADER.size)
    rgb=bytearray(SIZE)
    while channels:
        active,_,_=select.select(list(channels),[],[])
        for fd in active:
            if not exact(fd,header):
                os.close(channels.pop(fd)); os.close(fd)
                continue
            frame,=HEADER.unpack(header)
            assert frame>=0 and exact(fd,rgb)
            crc=zlib.crc32(rgb)
            stamp=time.perf_counter_ns()
            write(channels[fd],ACK.pack(frame,stamp,crc))


class Sink:
    def __init__(self):
        rd,self.tx=zip(*(os.pipe() for _ in range(2)))
        self.rx,ack=zip(*(os.pipe() for _ in range(2)))
        self.proc=mp.get_context('fork').Process(target=consume,args=(rd,self.tx,ack,self.rx),daemon=True)
        self.proc.start()
        for fd in [*rd,*ack]:
            os.close(fd)

    def send(self,lane,i,image):
        assert image.nbytes==SIZE
        write(self.tx[lane],HEADER.pack(i)); write(self.tx[lane],image)
        answer=bytearray(ACK.size)
        assert exact(self.rx[lane],answer)
        j,at,crc=ACK.unpack(answer); assert j==i
        return at,crc

    def close(self):
        for fd in self.tx:
            os.close(fd)
        self.proc.join(timeout=10)
        assert self.proc.exitcode==0
        for fd in self.rx:
            os.close(fd)
