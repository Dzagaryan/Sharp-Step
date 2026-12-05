"""Allow the sealed scorer to export NumPy integer counts through standard JSON."""
import json
import analyze
import numpy as np

default=json.JSONEncoder.default

def encode_scalar(self,obj):
    if isinstance(obj,np.generic):
        return obj.item()
    return default(self,obj)

if __name__=="__main__":
    json.JSONEncoder.default=encode_scalar
    analyze.main()
