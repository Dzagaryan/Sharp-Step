"""Render the two fast methods on the first assigned route, using the verified received full RGB."""
import hashlib
import json
from pathlib import Path
import subprocess

import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT=Path(__file__).resolve().parent
DATA=ROOT.parent/"north-star-acquisition-confirm-v1"
def read(p):
    return json.loads(p.read_text())
def fmt(v):
    return f"{v:.2f}".replace(".",",")
def face(size,bold=False):
    name="DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf"
    return ImageFont.truetype(f"/usr/share/fonts/truetype/dejavu/{name}",size)

design=read(DATA/"design.json")
route,branch=sorted(design["assignments"])[0]
event=next(x["signal_s"] for x in design["clips"] if x["clip_id"]==route)
cases=[]
for arm,label in (("Sm6x","Сенсоры"),("Pm6x","Сенсоры и ранний план")):
    folder=DATA/"cases"/f"{route}-{branch}-{arm}-stop"
    cam=read(folder/"vision"/"camera.json")["frames"]
    epoch=read(folder/"wall-clock.json")["epoch_monotonic_s"]
    with np.load(folder/"vision"/"camera.npz") as a,np.load(folder/"vision"/"motor-rgb.npz") as m,np.load(folder/"actual-actions.npz") as act:
        rgb=dict(zip(m["frame_id"],m["enhanced_rgb"],strict=True))
        raw=a["raw_rgb"]; actors=act["raw_actor_12"]
        for n,image in rgb.items():
            assert (hashlib.sha256(image.tobytes()).hexdigest()==cam[n]["consumer_rgb_sha256"]==cam[n]["enhanced_sha"])
            k=round(cam[n]["ack_native_s"]*50)
            assert hashlib.sha256(actors[k].tobytes()).hexdigest()==cam[n]["ack_actor_sha256"]
    cases.append((label,cam,epoch,raw,rgb))
w,h=828,686
out=ROOT/"recorded-rgb.mp4"
command=["ffmpeg","-y","-loglevel","error","-threads","1","-f","rawvideo","-pixel_format","rgb24","-video_size",f"{w}x{h}",
         "-framerate","30","-i","pipe:0","-an","-c:v","libx264","-threads","1","-crf","17","-preset","fast","-pix_fmt","yuv420p",
         "-movflags","+faststart",str(out)]
title,font,small=face(22,True),face(16),face(14)
ink="#f3f5f5"; muted="#bfced1"; bg="#172328"
with subprocess.Popen(command,stdin=subprocess.PIPE) as proc:
    for i in range(102):
        center=cases[0][1][i]["center_s"]
        image=Image.new("RGB",(w,h),bg)
        canvas=ImageDraw.Draw(image)
        canvas.text((20,10),"Go2 в симуляторе  ·  независимый маршрут 01",font=title,fill=ink)
        light="красный" if center>=event else "зелёный"
        canvas.text((20,45),f"Кадр {i:03d}/101     Центр {fmt(center)} с     Свет в центре экспозиции — {light}",font=font,fill=muted)
        canvas.text((20,74),"Сырой RGB камеры",font=font,fill=ink)
        canvas.text((422,74),"Улучшенный RGB, полученный контроллером",font=font,fill=ink)
        for n,(label,cam,epoch,raw,rgb) in enumerate(cases):
            y=101+276*n
            image.paste(Image.fromarray(raw[i]),(20,y))
            r=cam[i]
            if i in rgb:
                image.paste(Image.fromarray(rgb[i]),(422,y))
                delta=1000*(r["ack_wall_s"]-epoch-(i+.5)/30)
                if r["ack_forward_m_s"]==0:
                    action="команда 0 м/с"
                else:
                    action=f"команда {fmt(r['ack_forward_m_s'])} м/с"
                data=f"{fmt(delta)} мс до привода · {action}"
            else:
                data="нет квитанции привода"
            canvas.text((20,y+223),f"{label}  ·  выдержка {r['exposure_ms']} мс",font=font,fill=ink)
            canvas.text((422,y+223),data,font=font,fill=ink)
        canvas.text((20,647),"384×216 на изображение · 30 кадров/с · время до привода от единого планового центра",font=small,fill=muted)
        proc.stdin.write(image.tobytes())
    proc.stdin.close()
    assert proc.wait()==0
print(f"{route}/{branch}, {event=} seconds, 102 frames at 30 Hz.")
