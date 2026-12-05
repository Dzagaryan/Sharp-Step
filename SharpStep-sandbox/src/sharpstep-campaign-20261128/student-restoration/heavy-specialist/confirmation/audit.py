"""Independently check full RGB and integrality, only after a complete registered look exists."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
from skimage.metrics import structural_similarity

def read(path):
    return json.loads(path.read_text())
def file_sha(path):
    with path.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def image_sha(image):
    return hashlib.sha256(np.ascontiguousarray(image).tobytes()).hexdigest()
def run(root,n):
    result=read(root/f'look-{n}.json')
    assert result['assigned']==n
    manifest={};outputs=0;frames=0;ssim=0;sseerr=0.;dberr=0.;simerr=0.
    for i in range(1,n+1):
        k=f'{i:04}';rows=read(root/f'scores/{k}.json')
        paths=[root/f'scores/{k}.json',root/f'outcomes/{k}.json']
        if rows:
            obs=root/f'frames/{k}.npz';rgb=root/f'scores/rgb/{k}.npz';mot=root/f'motion/{k}.npz'
            paths.extend([obs,rgb,mot])
            with np.load(obs,allow_pickle=False) as f:
                noisy,sharp,ids=f['noisy'],f['sharp'],f['frame_id']
            np.testing.assert_array_equal(ids,[r['frame'] for r in rows])
            for r,img,ref in zip(rows,noisy,sharp):
                assert image_sha(img)==r['noisy_sha256'] and image_sha(ref)==r['sharp_sha256']
            with np.load(rgb,allow_pickle=False) as f:
                np.testing.assert_array_equal(ids,f['frame_id'])
                assert set(f.files)-{'frame_id'}==set(rows[0]['methods'])
                for m in rows[0]['methods']:
                    imgs=f[m]
                    assert imgs.dtype==np.uint8 and imgs.shape==(len(ids),216,384,3)
                    for img,ref,r,fr in zip(imgs,sharp,rows,ids):
                        v=r['methods'][m]
                        assert image_sha(img)==v['rgb_sha256']
                        squared=np.square(img.astype('i4')-ref)
                        assert squared.size==v['n'] and squared.sum(dtype='i8')==v['sse']
                        mse=squared.mean(dtype='f8')
                        sseerr=max(sseerr,abs(v['mse']-mse))
                        dberr=max(dberr,abs(10*np.log10(255**2/mse)-v['psnr']),
                                abs(10*np.log10(255**2/squared[8:-8,8:-8].mean(dtype='f8'))-v['crop8']))
                        if fr==52:
                            val=np.mean([structural_similarity(img[:,:,c],ref[:,:,c],data_range=255) for c in range(3)])
                            simerr=max(simerr,abs(val-v['ssim']));ssim+=1
                        outputs+=1
            frames+=len(rows)
        manifest.update({str(p.relative_to(root)):file_sha(p) for p in paths})
    assert frames==result['available_frames'] and outputs==frames*10
    assert max(sseerr,dberr,simerr)<1e-10
    manifest_file=root/f'artifacts-{n}.sha256'
    manifest_file.write_text(''.join(f'{v}  {k}\n' for k,v in sorted(manifest.items())))
    audit=dict(assigned=n,paired_frames=frames,full_rgb_outputs=outputs,ssim_checks_frame52=ssim,
       maximum_absolute_mse_discrepancy=sseerr,maximum_absolute_psnr_or_crop8=dberr,
       maximum_absolute_ssim_discrepancy=simerr,files_hashed=len(manifest),manifest_sha256=file_sha(manifest_file))
    (root/f'audit-{n}.json').write_text(json.dumps(audit,indent=1)+'\n')
    print(audit)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',required=True,type=Path)
    p.add_argument('--n',required=True,type=int,choices=(90,180,360));a=p.parse_args();run(a.root,a.n)
