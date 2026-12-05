from pathlib import Path
import inspect
import shutil
import torch
from processor import HERE,FastProcessor,History
if __name__=="__main__":
    torch.set_num_threads(2)
    root=HERE/"portable"
    header='import cv2\nimport numpy as np\n\ny,x=np.indices((216,384),dtype="f4")\nGRID=np.stack((x,y),axis=2)\n\n'
    (root/"history.py").write_text(header+inspect.getsource(History))
    shutil.copyfile(HERE.parents[1]/"north-star-readout-bench-v1/filter.cpp",root/"photon.cpp")
    proc=FastProcessor("video")
    x=torch.zeros((1,9,216,384),dtype=torch.float32).contiguous(memory_format=torch.channels_last)
    with torch.inference_mode():
        trace=torch.jit.trace(proc.model,(x,x[:,6:9],torch.zeros(1,2)),check_trace=True)
        trace.save(str(root/"video.pt"))
