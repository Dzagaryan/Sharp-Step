"""Show the same near-surface crop for the input, reference, and all five direct-input models."""
import csv
import numpy as np
from PIL import Image,ImageDraw,ImageFont
import torch
from near_surface import ROOT
from study_data import HERE,ARMS,save_json
from screen import configure, SEEDS
from development_inputs import DevelopmentInputs
from optical_fusion import OpticalFusion
from campaign_models import folder
from convergence_validation import load_frames

@torch.inference_mode()
def run():
    configure()
    with (ROOT/"development_validation-frames.csv").open() as f:
        chosen=min(csv.DictReader(f),key=lambda r:(float(r["median_depth"]),r["route"],int(r["frame"])))
    data=DevelopmentInputs("development_validation");j=int(chosen["frame"])
    i=next(i for i,r in enumerate(data.routes) if r.r["key"]==chosen["route"])
    raw=data.routes[i].x[j];sharp=data.routes[i].y[j]
    names={"rgb":"Картинка","path":"Картинка + траектория камеры","path_commands":"Картинка + траектория + команды",
           "path_sensors":"Картинка + траектория + датчики","full":"Картинка + траектория + команды + датчики"}
    mse=lambda x:np.mean((x.astype("f8")-sharp)**2)
    panels=[("Смазанный кадр",raw,mse(raw)),("Резкий эталон",sharp,None)]
    values={}
    for arm in ARMS:
        net=OpticalFusion("usr").eval()
        path=folder("long__usr",arm,SEEDS[0])
        net.load_state_dict(torch.load(path/"best.pt",map_location="cpu",weights_only=True))
        args,_=data.batch([(i,j,0,0)],arm,device="cpu")
        out=net(*args)[0].clamp(0,1).mul(255).round().byte().permute(1,2,0).numpy()
        m=mse(out);native=load_frames(HERE/"long-budget/maneuver-validation"/("long-budget-usr-"+arm+".csv"))[chosen["family"],chosen["route"],str(j)]
        if abs(m-native)>.05:raise ValueError((arm,j,m,native))
        values[arm]=dict(mse=m,archived=native)
        panels.append((names[arm],out,m))
    box=(100,48,285,166);w,h=324,252;canvas=Image.new("RGB",(w*4,2*h+76),"white");draw=ImageDraw.Draw(canvas)
    font=ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",14)
    bold=ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",19)
    draw.text((12,8),f"Самая близкая поверхность в шести валидационных семействах  ·  {chosen['route']}, кадр {j}",font=bold,fill=(30,48,52))
    draw.text((12,40),f"Медиана глубины {1000*float(chosen['median_depth']):.1f} мм. Один центральный фрагмент 185 × 118. MSE под фрагментами рассчитана по целому кадру 384 × 216.",font=font,fill=(40,65,68))
    for k,(label,image,score) in enumerate(panels):
        x=(k%4)*w+10;y=(k//4)*h+76
        crop=Image.fromarray(image).crop(box).resize((300,191),Image.Resampling.NEAREST)
        canvas.paste(crop,(x,y));draw.text((x,y+194),label,font=font,fill=(25,45,46))
        if score is not None:draw.text((x,y+215),f"MSE {score:.2f}",font=font,fill=(40,65,68))
    canvas.save(ROOT/"example.png")
    save_json(ROOT/"example.json",dict(selection="minimum median depth on strong development-validation frames",crop=box,frame=chosen,recipe="long__usr",seed=SEEDS[0],weights_and_saved_rgb8_agree_with_archived_mse=values))

if __name__=="__main__":run()
