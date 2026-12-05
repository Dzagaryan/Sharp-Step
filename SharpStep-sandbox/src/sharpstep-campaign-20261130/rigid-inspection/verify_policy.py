from setup import *
from policy import *
def main():
    sysid=read(D/'system.json');pkt=dict(start=.8,stop=1.28,ramp=.04,vy=.55)
    assert np.allclose([goalrate(pkt,x) for x in [.75,.8,.82,1.,1.26,1.3]],[0,0,.275,.55,.275,0])
    clock=np.arange(0,1.504,.005);w0=np.zeros((len(clock),3));wv=w0.copy();wv[:,2]=1.
    zero=rotate(np.array([U,V]),.05,.15,clock,w0);one=rotate(np.array([U,V]),.05,.15,clock,wv)
    assert abs(zero)<1e-12 and abs(one-.1)<1e-8
    ctrl={m:Policy(m,sysid,.8) for m in ['visual72','gyro72','feed','feedplan','mpc','plan']}
    ss=[];after=[];y=[]
    for i,t in enumerate(np.arange(0,1.501,.02)):
        ts=clock[clock<=t+1e-10];rates=w0[:len(ts)];f=[(v+.04,v,np.array([U+8.,V]),j) for j,v in enumerate(np.arange(.05,t+.001,.10))]
        got={m:h.use(t,f,ts,rates,goalrate(pkt,t),pkt if t>=.68-1e-10 else None)[0] for m,h in ctrl.items()}
        if f and f[0][0]<=t:y.append(got['gyro72'])
        if t<.68-1e-10:ss.append([got['mpc']-got['plan'],got['feed']-got['feedplan']])
        else:after.append(got['mpc']-got['plan'])
    assert np.max(abs(np.array(ss)))==0 and np.max(np.abs(after))>0 and max(y)<0
    write(D/'verification.json',dict(positive_yaw_stationary_point_right_rad=one,zero_yaw=zero,
        pre_shadow_max=float(np.max(abs(np.array(ss)))),synthetic_post_max_command_delta=float(np.max(np.abs(after))),p_sign=float(np.median(y))))
if __name__=='__main__':main()
