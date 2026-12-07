"""Build the training gallery and family-disjoint search lists for external exemplar restoration."""
from pathlib import Path
import numpy as np
from sklearn.decomposition import PCA
from choice_train import Samples,get_donors
from exemplar_model import Gallery, K, NTILES, SEED, geometry, tiles, visual
from selection import digest
from study_data import HERE,save_json,write_rows
from data import read

ROOT=HERE/'exemplar-memory'


def split_items(source):
    for frame_index,(i,j) in enumerate(source.keys):
        route=source.data.routes[i]
        frame=route.r['ids'][j]
        anchor=source.anchors[i][source.ordinal[i][int(frame)]]
        yield frame_index,i,j,route,frame,anchor


def raw_histories(src):
    return [np.stack([sequence[i][j].ravel() for i,j in src.keys]) for sequence in (src.data.sensors,src.data.commands)]


def make_gallery(src):
    path=ROOT/'gallery.npz'
    if path.exists():return
    rng=np.random.default_rng(SEED+31)
    hist=raw_histories(src)
    payload={};encoded=[]
    for prefix,h in zip(('s','c'),hist,strict=True):
        pca=PCA(n_components=12,svd_solver='randomized',random_state=SEED).fit(h)
        mean=pca.mean_.astype('f4');basis=pca.components_.T.astype('f4');scale=np.sqrt(pca.explained_variance_).clip(.05).astype('f4')
        payload.update({prefix+'_mean':mean,prefix+'_basis':basis,prefix+'_scale':scale})
        encoded.append((((h-mean)@basis)/scale).clip(-8,8).astype('f4'))
    features=[];paths=[];res=[];families=[];frames=[];positions=[]
    for row,i,j,route,frame,anchor in split_items(src):
        ids=rng.choice(NTILES,16,replace=False)
        aa=tiles(anchor)[ids];xx=tiles(route.x[j])[ids];yy=tiles(route.y[j])[ids]
        features.append(visual(xx,aa));paths.append(geometry(src.data.paths[i][j],ids))
        res.append((yy.astype('i2')-aa).reshape(16,-1));positions.extend(ids)
        families.extend([route.r['family']]*16);frames.extend([row]*16)
    v=np.concatenate(features);mean=v.mean(0);scale=v.std(0).clip(1.0);f=np.array(frames)
    payload.update(vis=((v-mean)/scale).clip(-8,8),v_mean=mean,v_scale=scale,path=np.concatenate(paths),
                   s=encoded[0][f],c=encoded[1][f],residual=np.concatenate(res),family=np.array(families),tile=np.array(positions),frame=f)
    if len(set(families))!=12 or len(v)!=2376*16:raise ValueError('Gallery population')
    np.savez(ROOT/'gallery.partial.npz',**payload);(ROOT/'gallery.partial.npz').replace(path)
    write_rows(ROOT/'gallery-frames.csv',src.metadata(src.keys))
    print('training gallery',len(v),flush=True)


def build(split):
    out=ROOT/split
    if (out/'complete.json').exists():return
    out.mkdir(exist_ok=True)
    src=Samples(split)
    if split=='train':make_gallery(src)
    g=Gallery(ROOT/'gallery.npz')
    fams={r['family'] for r in src.metadata(src.keys)}
    training=set(g.data['family'])
    if (split=='train' and fams!=training) or (split!='train' and fams&training):raise ValueError('Family leakage')
    qcount=48 if split=='train' else NTILES
    n=len(src.keys)*qcount
    shapes={'vis':(20,'f4'),'path':(18,'f4'),'anchor':(192,'u1'),'sharp':(192,'u1'),'neighbors':(K,'i4')}
    arrays={k:np.lib.format.open_memmap(out/(k+'.partial.npy'),mode='w+',dtype=d,shape=(n,width)) for k,(width,d) in shapes.items()}
    rng=np.random.default_rng(SEED+32)
    for row,i,j,r,frame,a in split_items(src):
        ids=rng.choice(NTILES,qcount,replace=False) if split=='train' else np.arange(NTILES)
        aa=tiles(a)[ids];xx=tiles(r.x[j])[ids];yy=tiles(r.y[j])[ids]
        v,neigh=g.lookup(visual(xx,aa),r.r['family'] if split=='train' else None)
        if split=='train' and np.any(g.data['family'][neigh]==r.r['family']):raise ValueError('Retrieved training query family')
        sl=slice(row*qcount,(row+1)*qcount)
        for key,val in zip(shapes,(v,geometry(src.data.paths[i][j],ids),aa.reshape(qcount,-1),yy.reshape(qcount,-1),neigh),strict=True):
            arrays[key][sl]=val
    for key,arr in arrays.items():
        arr.flush();(out/(key+'.partial.npy')).replace(out/(key+'.npy'))
    s,c=raw_histories(src)
    foreign=np.arange(len(src.keys))
    if split=='validation':
        donors=get_donors(src);lookup={k:i for i,k in enumerate(src.keys)}
        foreign=np.array([lookup[donors[k]] for k in src.keys])
    np.savez(out/'histories.npz',s=g.history(s,'s'),c=g.history(c,'c'),foreign=foreign)
    write_rows(out/'frames.csv',src.metadata(src.keys))
    save_json(out/'complete.json',dict(frames=len(src.keys),families=sorted(fams),tiles_per_frame=qcount,tiles=n,
                                       gallery_sha256=digest(ROOT/'gallery.npz')))
    print(split,n,flush=True)
