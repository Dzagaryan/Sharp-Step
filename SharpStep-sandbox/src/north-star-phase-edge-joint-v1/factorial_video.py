"""Four native closed loops on one world event, with true exposures and recorded motor commands."""
import json
from pathlib import Path
import subprocess
import numpy as np
from PIL import Image,ImageDraw,ImageFont

root=Path(__file__).resolve().parent
old=root.parent/"north-star-edge-confirm-v1"
stimulus=1.7853333333333334
sources=[]
for folder,a in ((old,"S"),(root,"S6"),(old,"E"),(root,"E6")):
    case=folder/"cases"/f"edge-confirm-01-right-{a}-stop"
    scene=json.loads((case/"controller.json").read_text())
    assert abs(scene["signal_s"]-stimulus)<1e-9
    with np.load(case/"vision/motor-rgb.npz") as f:
        np.testing.assert_array_equal(f["frame_id"],np.arange(102));rgb=f["enhanced_rgb"]
    rows=json.loads((case/"vision/camera.json").read_text())["frames"]
    sources.append((rgb,rows))

font="/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
bold="/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
text=ImageFont.truetype(font,15);small=ImageFont.truetype(font,13)
title=ImageFont.truetype(bold,24);label=ImageFont.truetype(bold,16)
dark="#193536"
names=["Исходная фаза · базовое распознавание","+6 мс · базовое распознавание","Исходная фаза · краевое распознавание","+6 мс · краевое распознавание"]
words={"go":"зелёный","stop":"красный","unknown":"не распознан"}
proc=subprocess.Popen(["ffmpeg","-v","error","-y","-f","rawvideo","-pixel_format","rgb24","-video_size","900x676","-framerate","30","-i","-",
    "-c:v","libx264","-threads","1","-preset","fast","-crf","17","-pix_fmt","yuv420p","-movflags","+faststart",str(root/"before-after-motor.mp4")],stdin=subprocess.PIPE)
try:
    for i in range(102):
        view=Image.new("RGB",(900,676),"#f6f7f4");draw=ImageDraw.Draw(view)
        draw.text((16,8),"Съёмка, распознавание и команда привода Go2",font=title,fill=dark)
        draw.text((16,42),f"Кадр {i:03d} · 30 FPS · Свет меняется в 1,7853 с на одном и том же правом повороте",font=text,fill="#486269")
        for j,(rgb,rows) in enumerate(sources):
            x=16+442*(j%2);y=74+291*(j//2)
            draw.text((x,y),names[j],font=label,fill=dark)
            r=rows[i]
            view.paste(Image.fromarray(rgb[i]).resize((426,240),Image.Resampling.BILINEAR),(x,y+25))
            line=f"{words[r['decision']]} · команда {r['ack_forward_m_s']:.2f} м/с · затвор {int(r['exposure_ms'])} мс"
            draw.text((x,y+269),line.replace('.',','),font=text,fill=dark)
        draw.text((16,654),"Четыре исполнения одного манёвра. На экране полные RGB-кадры, полученные контроллером.",font=small,fill="#486269")
        proc.stdin.write(view.tobytes())
finally:
    proc.stdin.close()
    if proc.wait():raise RuntimeError("video encoding failed")
