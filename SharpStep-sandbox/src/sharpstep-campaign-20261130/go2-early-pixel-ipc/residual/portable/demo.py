from predictor import *
def main():
    cv2.setNumThreads(1)
    with np.load(OUT/'prefix.npz') as z,np.load(OUT/'expected-sink.npz') as expected:
        fresh={k:z[k] for k in ('it','iv','st','legs','ct','cmd')}
        for c in ('it','st','ct'):assert fresh[c][-1]<=z['T']-.0025
        i,u=assign_fast(z['old']);np.testing.assert_array_equal(i,expected['past_id'])
        q=observed(z['old'],z['current'],u,float(z['t0']),float(z['t']),float(z['T']),fresh,z['K'])
        out=Routed().evaluate(q,fresh,float(z['t']),float(z['T']),z['K'])
        for k,a in out.items():np.testing.assert_allclose(a,expected[k],atol=2e-6,rtol=0)
        print(len(i),'past-image targets, 2 horizons, all outputs match the receiving process.')
if __name__=='__main__':main()
