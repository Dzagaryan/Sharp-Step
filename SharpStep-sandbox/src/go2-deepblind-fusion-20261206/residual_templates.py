"""Four empirical shutter-shape deviations fitted only on independently predicted historical training poses."""
import numpy as np
from sklearn.cluster import KMeans
from study_data import HERE,Inputs,FLAGS,predictor
from data import baseline
def run():
    data=Inputs("train");all_rows=[]
    for r in data.routes:
        p=predictor("feature",r.fold)(r.s,r.c,r.g,FLAGS["off"])
        d=2*(baseline.projected_pixels(r.truth,1.5)-baseline.projected_pixels(p,1.5)).mean(2)
        d=d[r.strength>=4.37]
        if len(d):all_rows.append(d)
    sample=np.concatenate(all_rows)
    centers=KMeans(n_clusters=4,n_init=12,random_state=126206).fit(sample.reshape(len(sample),-1)).cluster_centers_.reshape(4,5,2)
    nine=np.zeros((4,9,2),"f4")
    # Forward projected residual of a static scene point has opposite sign to the sampling correction.
    nine[:,::2]=-centers;nine[:,1::2]=-.5*(centers[:,:-1]+centers[:,1:])
    np.save(HERE/"round3/training-path-residuals.npy",nine)
if __name__=="__main__":run()
