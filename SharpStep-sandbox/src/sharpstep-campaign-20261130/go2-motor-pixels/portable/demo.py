"""Reproduce the two horizons from a released native prefix, with no labelling inputs."""
from predictor import *
def main():
    cv2.setNumThreads(1)
    engine=Predictor()
    with np.load(H/'prefix.npz') as z,np.load(H/'expected_predictions.npz') as expected:
        pairs=list(zip(z['left'],z['right']))
        inputs={k:z[k] for k in ('it','iv','st','legs','ct','cmd')}
        rig={k:z[k] for k in ('K','P','sign')}
        for h in (20,50):
            ids,out=engine.run(pairs,z['left_times'],z['right_times'],rig,inputs,h)
            difference=max(float(np.max(abs(a-expected[f'{h}_{name}']))) for name,a in out.items())
            assert difference<2e-6
            print(h,'ms',len(ids),'landmarks. Largest absolute difference in px480:',difference)
if __name__=='__main__':main()
