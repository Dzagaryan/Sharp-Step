"""Independent monotonic 30-Hz source and complete-frame RGB receiver."""
import mmap
import os
import struct
import sys
import time
import zlib
import numpy as np
RAW=struct.Struct('!IQQdI');RGB=struct.Struct('!IQQII');RECEIVED=struct.Struct('!IQI');START=struct.Struct('!Q')
SIZE=216*384
def send(fd,buf):
    view=memoryview(buf).cast('B')
    while view:view=view[os.write(fd,view):]
def take(fd,size):
    dst=bytearray(size);view=memoryview(dst)
    while view:
        count=os.readv(fd,[view])
        if not count:raise EOFError('Short packet')
        view=view[count:]
    return dst
def main():
    mode,rf,wf,mfd,source=sys.argv[1:];rf,wf,mfd=map(int,(rf,wf,mfd))
    if mode=='source':
        os.sched_setaffinity(0,{18})
        with np.load(source) as z:
            code=z['raw'];centers=z['centers']
        crcs=[zlib.crc32(x) for x in code]
        with mmap.mmap(mfd,0) as ring:
            send(wf,b'R');epoch=START.unpack(take(rf,START.size))[0]
            for i,(raw,t,crc) in enumerate(zip(code,centers,crcs)):
                due=epoch+round(i*1e9/30);gap=(due-time.monotonic_ns())*1e-9
                if gap>0:time.sleep(gap)
                ring[i*SIZE*2:(i+1)*SIZE*2]=memoryview(raw).cast('B')
                ready=time.monotonic_ns();send(wf,RAW.pack(i,due,ready,t,crc))
    else:
        os.sched_setaffinity(0,{23});n=int(source);send(wf,b'R')
        with mmap.mmap(mfd,0) as output:
            for i in range(n):
                j,due,ready,size,crc=RGB.unpack(take(rf,RGB.size));assert j==i and size==SIZE*3
                payload=memoryview(output)[i*size:(i+1)*size] if mode=='shared-sink' else take(rf,size)
                actual=zlib.crc32(payload);received=time.monotonic_ns()
                if actual!=crc:raise ValueError('RGB CRC mismatch')
                if mode!='shared-sink':output[i*size:(i+1)*size]=payload
                del payload
                send(wf,RECEIVED.pack(i,received,actual))
if __name__=='__main__':main()
