"""Check official TensorFlow Keras on a predeclared real frame and identical HDF5."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile

ROOT=Path(__file__).resolve().parent
RUNS=ROOT.parent
PUB=RUNS/"go2-published-baselines.uqFOEQkd"
def read(p):return json.loads(p.read_text())
def write(p,z):p.write_text(json.dumps(z,indent=1,allow_nan=False)+"\n")


def torch_check(out,work):
    import numpy as np
    import torch
    import infer as inference
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    name,branch=read(inference.DATA/"design.json")["assignments"][0]
    arm="Sm6x";i=36
    case=inference.DATA/"cases"/f"{name}-{branch}-{arm}-stop"/"vision"
    log=read(out/"outputs"/(name+"-"+arm+".json"))["frames"][0]
    assert log["frame_id"]==i
    with np.load(case/"camera.npz") as c:rgb=c["raw_rgb"][i]
    assert log["raw_sha"]==inference.FP(rgb)
    model=inference.DeepGyro(inference.PUB/"DeepBlind.hdf5").to("cpu",memory_format=torch.channels_last).eval()
    with torch.inference_mode():
        x=inference.network_input(rgb)
        y=model(x)[0].permute(1,2,0).contiguous().numpy()
    assert inference.FP(y)==log["network_sha"]
    with np.load(out/"outputs"/(name+"-"+arm+".npz")) as z:
        smooth=z["absolute"][0];modern=z["modern_png"][0]
    np.savez(work/"intermediate.npz",x=x.permute(0,2,3,1).contiguous().numpy(),y=y,expected=smooth,modern=modern)


def keras_check(out,work):
    sys.path[:0]=[str(PUB/"legacy-tf"),str(PUB/"DeepGyro")]
    os.environ["CUDA_VISIBLE_DEVICES"]="-1";os.environ["TF_ENABLE_ONEDNN_OPTS"]="1"
    import numpy as np
    import tensorflow as tf
    from keras.preprocessing.image import array_to_img
    from models import modelsClass
    tf.config.threading.set_intra_op_parallelism_threads(1);tf.config.threading.set_inter_op_parallelism_threads(1)
    with np.load(work/"intermediate.npz") as z:
        x,y,absolute,modern=[z[k] for k in ("x","y","expected","modern")]
    net=modelsClass(216,384).getDeepBlind()
    with (PUB/"DeepBlind.hdf5").open("rb") as f:h=hashlib.file_digest(f,"sha256").hexdigest()
    assert h==read(out/"outputs/implementation.json")["weights"]
    net.load_weights(str(PUB/"DeepBlind.hdf5"))
    pred=net(x,training=False).numpy()[0]
    delta=np.abs(pred-y);modern_equal=np.array_equal(modern,np.asarray(array_to_img(y)))
    a=np.rint(255*np.clip(pred,0,1)).astype("u1")
    diff=np.abs(a.astype("i2")-absolute)
    result=dict(route="acquisition-confirm-01",arm="Sm6x",frame=36,tf=tf.__version__,same_full_float_as_main_torch=True,
                max_abs=float(delta.max()),mean_abs=float(delta.mean()),radiometric_uint8_different=int(np.count_nonzero(diff)),
                channels=diff.size,radiometric_uint8_max_level=int(diff.max()),modern_keras_conversion_equal=bool(modern_equal))
    assert result["max_abs"]<1e-4 and modern_equal
    write(out/"parity.json",result)


if __name__=="__main__":
    parser=argparse.ArgumentParser();parser.add_argument("mode",choices=("torch","keras"))
    parser.add_argument("work",type=Path);parser.add_argument("--out",type=Path,default=ROOT)
    args=parser.parse_args()
    {"torch":torch_check,"keras":keras_check}[args.mode](args.out,args.work)
