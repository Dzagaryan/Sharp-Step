from engine import *
class Native:
    def __init__(self,head):
        self.lib=ctypes.CDLL(str(HERE/'conv.so'));self.lib.apply.argtypes=[P,ctypes.c_int]+[P]*13;self.lib.apply.restype=None
        def weight(layer):return layer.weight.detach().cpu().numpy()
        def bias(layer):return layer.bias.detach().cpu().numpy()
        def pad(x):return np.pad(x,[(0,0)]*(x.ndim-1)+[(0,16-x.shape[-1])])
        w=weight(head.output).squeeze();z=weight(head.local[4]).squeeze()
        data=[weight(head.entry).squeeze().T,bias(head.entry),weight(head.local[0]).transpose(2,3,1,0),bias(head.local[0]),weight(head.local[2]).reshape((3,8,8,3,3)).transpose(3,4,0,2,1),bias(head.local[2]),pad(w.T),pad((w@z).T),pad(bias(head.output)+w@bias(head.local[4]))]
        self.params=[np.ascontiguousarray(v,'f4') for v in data]
        self.tmp=[np.empty((108,192,24),'f4') for _ in range(3)]
    def __call__(self,x):
        dest=np.empty((108,192,12),'f4');self.lib.apply(x.ctypes.data,x.shape[2],*ca.ptr(*self.params,*self.tmp,dest));return dest
if __name__=='__main__':
    os.sched_setaffinity(0,{2})
    net=Residual().eval();net.load_state_dict(torch.load(LEARN/'models/rgb.pt',weights_only=True));head=Head(net,50,False).eval().to(memory_format=torch.channels_last);native=Native(head);torch.set_num_threads(1)
    rng=np.random.default_rng(8827);v=rng.uniform(-.5,.5,(108,192,112)).astype('f4');x=torch.from_numpy(v).permute(2,0,1)[None]
    with torch.inference_mode():
        tt=[];nn=[]
        for _ in range(20):
            now=time.perf_counter_ns();expected=head(x)[0].permute(1,2,0).contiguous().numpy();tt.append((time.perf_counter_ns()-now)/1e6)
            now=time.perf_counter_ns();actual=native(v);nn.append((time.perf_counter_ns()-now)/1e6)
    print(dict(native=np.quantile(nn[4:],[.5,.95]),torch=np.quantile(tt[4:],[.5,.95]),max_residual_error=np.abs(actual-expected).max(),mean=np.abs(actual-expected).mean()),flush=True)
