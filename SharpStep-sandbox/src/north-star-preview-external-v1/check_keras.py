"""Verify original Keras model and display transform on the prespecified real input."""
import json,os,sys
from pathlib import Path
p=Path(__file__).resolve().parent;src=p.parent/'go2-published-baselines.uqFOEQkd'
sys.path[:0]=[str(src/'legacy-tf'),str(src/'DeepGyro')]
os.environ['CUDA_VISIBLE_DEVICES']='-1';os.environ['TF_ENABLE_ONEDNN_OPTS']='1'
import numpy as np
import tensorflow as tf
from keras.preprocessing.image import array_to_img
from models import modelsClass
results={}
tf.config.threading.set_intra_op_parallelism_threads(4);tf.config.threading.set_inter_op_parallelism_threads(1)
for key,file in [('blind','DeepBlind.hdf5'),('gyro','DeepGyro.hdf5')]:
    with np.load(p/'parity'/(key+'.npz')) as a:
        x=a['input'];reference=a['torch_hwc'];saved=a['author_rgb']
    m=modelsClass(216,384)
    net=m.getDeepBlind() if key=='blind' else m.getDeepGyro()
    net.load_weights(str(src/file))
    data=x if key=='blind' else [x[:,:,:,:3],x[:,:,:,3:4],x[:,:,:,4:5]]
    y=net(data,training=False).numpy()[0]
    delta=np.abs(reference-y)
    rgb=np.asarray(array_to_img(reference))
    results[key]=dict(max_abs=float(delta.max()),mean_abs=float(delta.mean()),reference_rgb_conversion_equal=bool(np.array_equal(saved,rgb)),
                      valid=bool(delta.max()<=1e-4 and np.array_equal(saved,rgb)),tensorflow=tf.__version__)
    print(key,results[key],flush=True)
    tf.keras.backend.clear_session()
(p/'parity'/'results.json').write_text(json.dumps(results,indent=2)+'\n')
assert all(r['valid'] for r in results.values())
