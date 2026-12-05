"""Execute official source for format checks; no weights, restored image or quality metrics."""
import ast
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import numpy as np
import torch
import torchvision

from inputs import HERE,RGB,H,W,K,GRID,Route,images,motion_field

sys.path.insert(0,str(HERE/'upstream'))
from model import GyroDeblurNet

def build_model():
    return GyroDeblurNet(img_channel=3,width=32,enc_blk_nums=[2,2,2],middle_blk_num=16,dec_blk_nums=[1,1,1])

def author_field(times,rates):
    """Use released functions; give author's timestamp placeholder and calibration actual values."""
    src=ast.parse((HERE/'upstream/generate_camera_motion_field.py').read_text())
    funcs=[n for n in src.body if isinstance(n,ast.FunctionDef)]
    work=next(n for n in funcs if n.name=='generate_camera_motion_field')
    stmt=next(n for n in work.body if isinstance(n,ast.Assign) and isinstance(n.targets[0],ast.Name) and n.targets[0].id=='starting_point')
    assert isinstance(stmt.value,ast.Constant) and stmt.value.value is Ellipsis
    stmt.value=ast.copy_location(ast.Constant(0),stmt.value)
    env=dict(np=np,os=__import__('os'),einsum=np.einsum,center_vectors=GRID,
             timestamp=np.rint(times*1e9).astype('i8'),ang_vel_x=rates[:,0],ang_vel_y=rates[:,1],ang_vel_z=rates[:,2])
    exec(compile(ast.Module(funcs,type_ignores=[]),'released-CMF-functions','exec'),env)
    env['compute_homography']=lambda r:K@r@np.linalg.inv(K)
    with TemporaryDirectory(dir=HERE) as dest:
        p=Path(dest)/'test/camera_motion_field';p.mkdir(parents=True)
        env['generate_camera_motion_field']('field','test',dest)
        return np.load(p/'field.npy')

def arch_contract():
    torch.set_num_threads(1)
    with torch.device('meta'):
        net=build_model().eval()
        img=torch.empty(1,3,H,W);gyro=torch.empty(1,16,H//2,W//2)
        y=net(img,gyro,gyro,100)
        assert y.shape==img.shape and y.device.type=='meta'
    # Check the installed CPU sampling kernel used by the released architecture with an analytical identity.
    x=torch.arange(25,dtype=torch.float32).reshape(1,1,5,5)
    w=torch.zeros(1,1,3,3);w[0,0,1,1]=1
    out=torchvision.ops.deform_conv2d(x,torch.zeros(1,18,5,5),w,padding=(1,1),mask=torch.ones(1,9,5,5))
    torch.testing.assert_close(x,out,rtol=0,atol=0)
    return dict(author_model_meta_output_shape=list(y.shape),parameters=sum(p.numel() for p in net.parameters()),
             meta_device=str(y.device),cpu_deform_conv_identity_max_error=0,torch=torch.__version__,
             torchvision=torchvision.__version__,cuda_device=torch.cuda.is_available())

def verify():
    checks=arch_contract();t=.2+np.arange(11)*.002
    rng=np.random.default_rng(311260)
    rates=rng.normal(size=(11,3))
    check=dict()
    for key,v in {'zero':np.zeros((11,3)),'varying':rates,'rightward_scene_yaw':np.tile([0.,-1.,0.],(11,1))}.items():
        a=motion_field(t,v);b=author_field(t,v)
        err=float(np.max(np.abs(a-b)));assert err<2e-5
        check[key]=dict(official_max_error_px=err,x_steps_center=a[H//4,W//4,::2].tolist(),y_steps_center=a[H//4,W//4,1::2].tolist())
    assert np.max(np.abs(motion_field(t,np.zeros((11,3)))))<1e-8
    assert min(check['rightward_scene_yaw']['x_steps_center'])>.68
    # All direct and common-quality checks remain free of a checkpoint/model prediction.
    design=json.loads((RGB/'design.json').read_text());rows=[];sample={}
    for item in design['clips']:
        c=item['clip_id'];bank=Route(c);ids,clean,noisy,sharp=images(c)
        assert clean.shape==noisy.shape==sharp.shape==(15,H,W,3)
        legacy=json.loads((HERE.parent/'published-optics/records'/f'gyro-{c}.json').read_text())['rows']
        earlier={r['frame']:r['samples'] for r in legacy if not r['noisy']}
        for j,i in enumerate(ids):
            for profile in ('nominal','fast'):
                nodes,rate,rec=bank.nodes(i,profile);field=motion_field(nodes,rate)
                if profile=='nominal':assert rec['arrived_count']==earlier[i]
                assert field.shape==(H//2,W//2,16) and field.dtype==np.float32 and np.isfinite(field).all()
                if j==0:
                    oracle=author_field(nodes,rate);diff=float(np.max(np.abs(field-oracle)));assert diff<1e-5
                    rec['official_fullfield_max_error_px']=diff
                if c=='01' and j==0:
                    sample[profile]=field
                rec.update(clip=c,profile=profile,field_sha256=hashlib.sha256(field.tobytes()).hexdigest(),
                        avg_abs_element_px=float(np.abs(field).mean()),max_abs_element_px=float(np.abs(field).max()))
                rows.append(rec)
    np.savez_compressed(HERE/'example-cmf.npz',**sample)
    (HERE/'field-inputs.json').write_text(json.dumps(rows,indent=1,allow_nan=False)+'\n')
    summary={}
    for p in ('nominal','fast'):
        group=[r for r in rows if r['profile']==p]
        summary[p]=dict(frames=len(group),arrived_in_exposure=dict(Counter(r['arrived_measured_in_exposure'] for r in group)),
            distinct_rate_nodes=dict(Counter(r['distinct_node_rates'] for r in group)),official_checked=sum('official_fullfield_max_error_px' in r for r in group),
            max_official_deviation_px=max(r.get('official_fullfield_max_error_px',0) for r in group),
            max_abs_element_px=max(r['max_abs_element_px'] for r in group))
    result=dict(architecture=checks,geometric_fixtures=check,common_formats=summary,measured_quality=None)
    (HERE/'compatibility.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    print(json.dumps(result,indent=1))
if __name__=='__main__':verify()
