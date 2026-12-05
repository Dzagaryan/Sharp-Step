"""Run the frozen auditor with serialization of NumPy's scalar integers/bools."""
import json
import numpy as np
from independent_phase import main

class NumPyScalars(json.JSONEncoder):
    def default(self, obj):
        if isinstance(obj, np.generic):
            return obj.item()
        return super().default(obj)

dumps=json.dumps
def serializable(*args,**kw):
    kw.setdefault("cls", NumPyScalars)
    return dumps(*args,**kw)
json.dumps=serializable
if __name__=='__main__':
    main()
