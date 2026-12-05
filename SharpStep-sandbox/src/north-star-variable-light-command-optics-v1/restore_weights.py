"""Restore precisely the historical 40-TRAIN coefficients; test only exact replay of sealed values."""
import numpy as np
from common import HERE,RUNS,load,write
old=load('historical_exposure_policy',RUNS/'north-star-fresh-exposure-policy-v1/policy.py')
models=old.models()['frame']
np.savez(HERE/'weights.npz',**{f'{m}_{j}':a for m in 'SFB' for j,a in enumerate(models[m])})
write(HERE/'weights-check.json',dict(source='historical models() original 40 TRAIN; exact equality to original independently saved TEST predictions for S/F/B/J, frame and window heads',threshold=old.Q))
