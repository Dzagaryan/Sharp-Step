"""FFmpeg 6.1 read-only MP4 sample demux and zero-copy 8-bit Y view for Go2 H.265."""
import ctypes as c
from ctypes.util import find_library
import numpy as np
P=c.c_void_p;I=c.c_int;L=c.c_int64
def load(name,symbols):
    lib=c.CDLL(find_library(name))
    for name,(result,args) in symbols.items():
        f=getattr(lib,name);f.restype=result;f.argtypes=args
    return lib
U=load('avutil',{'avutil_version':(I,[]),'av_opt_set':(I,[P,c.c_char_p,c.c_char_p,I]),
    'av_frame_alloc':(P,[]),'av_frame_free':(None,[c.POINTER(P)]),'av_frame_unref':(None,[P])})
C=load('avcodec',{'avcodec_version':(I,[]),'avcodec_find_decoder_by_name':(P,[c.c_char_p]),
    'avcodec_alloc_context3':(P,[P]),'avcodec_open2':(I,[P,P,P]),'avcodec_send_packet':(I,[P,P]),
    'avcodec_receive_frame':(I,[P,P]),'avcodec_free_context':(None,[c.POINTER(P)]),
    'av_packet_alloc':(P,[]),'av_packet_free':(None,[c.POINTER(P)]),'av_packet_unref':(None,[P]),
    'av_packet_make_writable':(I,[P]),'av_packet_clone':(P,[P])})
F=load('avformat',{'avformat_version':(I,[]),'avformat_open_input':(I,[c.POINTER(P),c.c_char_p,P,P]),
    'avformat_close_input':(None,[c.POINTER(P)]),'av_read_frame':(I,[P,P]),'av_seek_frame':(I,[P,I,L,I])})
assert (U.avutil_version()>>16,C.avcodec_version()>>16,F.avformat_version()>>16)==(58,60,60)

class AVPacket(c.Structure):
    _fields_=[('buf',P),('pts',L),('dts',L),('data',P),('size',I),('stream_index',I),('flags',I)]
class AVFrame(c.Structure):
    _fields_=[('data',P*8),('linesize',I*8),('extended_data',P),('width',I),('height',I),('nb_samples',I),('format',I)]

class Demux:
    def __init__(self,path,start):
        self.fmt=P();assert F.avformat_open_input(c.byref(self.fmt),str(path).encode(),None,None)==0
        self.packet=P(C.av_packet_alloc())
        assert F.av_seek_frame(self.fmt,0,int(start)*128,1)==0
    def read(self,expected):
        C.av_packet_unref(self.packet)
        assert F.av_read_frame(self.fmt,self.packet)==0
        p=AVPacket.from_address(self.packet.value)
        assert p.pts==p.dts==expected*128 and p.stream_index==0,(p.pts,p.dts,expected)
        return p.size
    def annex(self):
        assert C.av_packet_make_writable(self.packet)==0
        p=AVPacket.from_address(self.packet.value)
        # MP4 hvcC lengthSizeMinusOne=3. In-place conversion preserves FFmpeg padding.
        b=c.string_at(p.data,p.size);off=0;nal=[]
        while off<len(b):
            n=int.from_bytes(b[off:off+4],'big');assert n>=2 and off+n+4<=len(b)
            nal.append((b[off+4]>>1)&63)
            c.memmove(p.data+off,b'\x00\x00\x00\x01',4);off+=n+4
        return nal
    def close(self):
        C.av_packet_free(c.byref(self.packet));F.avformat_close_input(c.byref(self.fmt))

class Decoder:
    def __init__(self,gray=False):
        decoder=C.avcodec_find_decoder_by_name(b'hevc');self.ctx=P(C.avcodec_alloc_context3(decoder))
        assert U.av_opt_set(self.ctx,b'threads',b'1',0)==0
        if gray:assert U.av_opt_set(self.ctx,b'flags',b'+gray',0)==0
        assert C.avcodec_open2(self.ctx,decoder,None)==0
        self.frame=P(U.av_frame_alloc())
    def consume(self,packet,want):
        U.av_frame_unref(self.frame);assert C.avcodec_send_packet(self.ctx,packet)==0
        ret=C.avcodec_receive_frame(self.ctx,self.frame);assert ret==0,ret
        if want:
            f=AVFrame.from_address(self.frame.value);assert (f.width,f.height,f.format)==(1920,1456,0)
            h,w,s=f.height,f.width,f.linesize[0]
            return np.ctypeslib.as_array((c.c_ubyte*(h*s)).from_address(f.data[0])).reshape(h,s)[:,:w]
    def close(self):
        U.av_frame_free(c.byref(self.frame));C.avcodec_free_context(c.byref(self.ctx))
