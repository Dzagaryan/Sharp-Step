"""Load registered scorer and convert NumPy result scalars to JSON-native scalars."""
import json
from pathlib import Path
import sys
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
import score_live_stop

def publish(path, payload):
    data = json.dumps(payload,indent=2,allow_nan=False,default=lambda value: value.item() if isinstance(value,np.generic) else value)
    path.write_text(data+'\n')
score_live_stop.write_json=publish
score_live_stop.main()
