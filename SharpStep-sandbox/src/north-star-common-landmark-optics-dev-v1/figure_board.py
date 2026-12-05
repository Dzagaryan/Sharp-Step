"""Fixed illustration, frame 53 of each previously registered keep route."""
import argparse
import json
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from PIL.PngImagePlugin import PngInfo
H=Path(__file__).resolve().parent
p=argparse.ArgumentParser();p.add_argument('output',type=Path);a=p.parse_args()
W=384;hh=216;gap=8;top=43;row=250
sheet=Image.new('RGB',(3*W+4*gap,top+3*row),'white')
paint=ImageDraw.Draw(sheet)
font=ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',16)
small=ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',14)
for i,s in enumerate(['Исходная сцена, sharp','С неподвижным щитом, sharp','Щит и 3D-опоры при GS8+Photon']):
    paint.text((gap+(W+gap)*i,8),s,font=font,fill='black')
data=json.loads((H/'results.json').read_text());old=H.parent/'north-star-fast-turn-preview-optics-dev-v1'
for j,f in enumerate(sorted(data['families'])):
    c=f+'-keep';t=top+j*row
    def arr(folder,k,idx):return np.load(folder/(k+'.npy'),mmap_mode='r')[idx]
    base=H/'images'/c
    natural=arr(old/'images'/c,'sharp',53);sharp=arr(base,'sharp',5);im=arr(base,'photon8',5).copy()
    mask=arr(base,'id',5)==7
    edge=mask ^ (mask & np.roll(mask,1,axis=0)&np.roll(mask,-1,axis=0)&np.roll(mask,1,axis=1)&np.roll(mask,-1,axis=1))
    im[edge]=[255,128,20]
    from placement import D,geometry,PHYS,projected
    spec=next(q for q in D['clips'] if q['clip_id']==c)
    _,_,ps,rs,_=geometry(PHYS,spec)
    xyz=np.array([x['xyz_m'] for x in data['families'][f]['points']]);uv,_=projected(xyz,ps[53],rs[53])
    final=Image.fromarray(im);dots=ImageDraw.Draw(final)
    for (x,y),pt in zip(uv,data['families'][f]['points']):
        dots.ellipse((x-2,y-2,x+2,y+2),outline=(50,255,120) if pt['surface_id']==7 else (75,190,255),width=1)
    for i,img in enumerate([Image.fromarray(natural),Image.fromarray(sharp),final]):
        sheet.paste(img,(gap+i*(W+gap),t))
    paint.text((gap,t+hh+2),f'{f} / keep, кадр 53. Общих опор {len(uv)}. Зелёные точки на щите, синие на исходных поверхностях.',font=small,fill='black')
sheet.save(a.output)
