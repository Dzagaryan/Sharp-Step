"""Export paired, actually rendered views from the causal visual-feedback intervention."""
import json
from pathlib import Path
import subprocess

import numpy as np
from PIL import Image,ImageDraw,ImageFont

root=Path(__file__).resolve().parents[1]/"runs/north-star-servo-dev-v1"
arms=["disabled-0","raw-0"]
clips=[]
for k in arms:
    with np.load(root/k/"vision/frames.npz") as f:
        clips.append((f["raw"],f["box_center_x"],json.loads((root/k/"vision/controller.json").read_text())["rows"]))
fonts=Path("/usr/share/fonts/truetype/dejavu")
title=ImageFont.truetype(str(fonts/"DejaVuSans-Bold.ttf"),18)
small=ImageFont.truetype(str(fonts/"DejaVuSans.ttf"),14)
area=(800,346)
path=root/"visual-feedback.mp4"
process=subprocess.Popen(["ffmpeg","-loglevel","error","-y","-f","rawvideo","-pix_fmt","rgb24","-s",
        "800x346","-r","30","-i","-","-c:v","libx264","-preset","fast","-crf","18","-pix_fmt","yuv420p",
        "-movflags","+faststart",str(path)],stdin=subprocess.PIPE)
for i in range(len(clips[0][0])):
    canvas=Image.new("RGB",area,"#14242c");draw=ImageDraw.Draw(canvas)
    draw.text((12,7),"Go2 в PhysX · наведение на коробку",font=title,fill="white")
    draw.text((12,32),f"Один seed · 384×216 · GS 20 мс · время симуляции {(i+.5)/30:.2f} с",font=small,fill="#d2dfe4")
    for n,(rgb,gt,rows) in enumerate(clips):
        x=10+n*396; y=76
        draw.text((x,53),("Зрение отключено","Регулятор получает RGB")[n],font=small,fill="white")
        canvas.paste(Image.fromarray(rgb[i]),(x,y))
        for yy in range(y+4,y+212,10):
            draw.line((x+250,yy,x+250,yy+4),fill="#ffe678",width=2)
        xx=x+float(gt[i])
        draw.polygon([(xx-4,y+216),(xx+4,y+216),(xx,y+209)],fill="#ff702b")
        message="Кадр не назначен действию"
        if rows[i]["used_s"] is not None:
            ms=(rows[i]["used_s"]-rows[i]["center_s"])*1000
            message=f'Кадр {i:02d} · применён через {ms:.1f} мс'
        draw.text((x,298),message,font=small,fill="white")
    draw.text((10,323),"Пунктир — заданная колонка 250 px. Треугольник — истинный центр коробки.",font=small,fill="#d2dfe4")
    process.stdin.write(canvas.tobytes())
process.stdin.close()
if process.wait()!=0:
    raise RuntimeError("ffmpeg failed")
