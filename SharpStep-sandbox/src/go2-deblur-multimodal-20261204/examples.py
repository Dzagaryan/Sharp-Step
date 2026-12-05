"""Select typical, gain and loss examples by a criterion fixed for this descriptive figure."""
import hashlib
from pathlib import Path
import numpy as np
import torch
from PIL import Image,ImageDraw,ImageFont
from data import HERE,read,dump
from clearance import pixels
from pipeline import Pipeline,registered_input
from author_scores import score
FAMILY_FONT="/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
def examples():
    s=read(HERE/"selection.json");row={r["key"]:r for r in read(HERE/"routes.json")}
    methods=[s["best_rgb"],"SharpStep",s["best_finetuned"]]
    records={n:{(a["key"],a["frame"]):a for a in read(HERE/"scores"/(n+".json"))["records"]} for n in methods}
    ids=list(records["SharpStep"])
    def delta(i):return records[s["best_rgb"]][i]["mse"]-records["SharpStep"][i]["mse"]
    ranked=sorted(ids,key=delta)
    chosen=[("typical",ranked[len(ranked)//2]),("gain",ranked[-1]),("loss",ranked[0])]
    out=HERE/"examples";out.mkdir(exist_ok=True)
    metadata=[]
    for tag,(key,i) in chosen:
        r=row[key];idx=r["ids"].index(i);d=pixels(r);raw=np.load(d/"raw.npy",mmap_mode="r")[idx];sharp=np.load(d/"sharp.npy",mmap_mode="r")[idx]
        frames=[raw,sharp]
        for name in methods:
            m=Pipeline(name);image,recording,center=registered_input(key,i,m.arm>=2,m.arm==4)
            restored,_=m.restore(image,recording,center)
            actual=score(restored,sharp)["mse"];expected=records[name][key,i]["mse"]
            print(name,key,i,actual,expected,flush=True)
            assert abs(actual-expected)<1e-10
            frames.append(restored)
        # Shared crop at maximum raw-to-reference MSE among fixed non-overlapping 64 pixel tiles.
        ys=range(16,216-63,64);xs=range(0,384-63,64)
        y,x=max(((y,x) for y in ys for x in xs),key=lambda q:float(np.mean((raw[q[0]:q[0]+64,q[1]:q[1]+64].astype(float)-sharp[q[0]:q[0]+64,q[1]:q[1]+64])**2)))
        W=256;canvas=Image.new("RGB",(5*W,36+144+8+224),(255,255,255));draw=ImageDraw.Draw(canvas)
        font=ImageFont.truetype(FAMILY_FONT,16)
        labels=["Смазанный кадр","Резкий эталон","Лучший RGB","SharpStep","DeepBlind + путь"]
        for j,(im,title) in enumerate(zip(frames,labels)):
            picture=Image.fromarray(im);picture.save(out/f"{tag}-{j}.png")
            view=picture.resize((W,144));mark=ImageDraw.Draw(view)
            mark.rectangle((x*W/384,y*144/216,(x+64)*W/384,(y+64)*144/216),outline="#ff8d29",width=2)
            canvas.paste(view,(j*W,36))
            crop=picture.crop((x,y,x+64,y+64)).resize((224,224),Image.Resampling.NEAREST)
            canvas.paste(crop,(j*W+16,188));draw.text((j*W+8,6),title,font=font,fill="#18333c")
        canvas.save(out/f"{tag}.png")
        metadata.append(dict(tag=tag,route=key,frame=i,kind=r["kind"],gain_mse=delta((key,i)),crop_xy=[x,y]))
    dump(out/"selection.json",metadata)
if __name__=="__main__":
    torch.set_num_threads(2);examples()
