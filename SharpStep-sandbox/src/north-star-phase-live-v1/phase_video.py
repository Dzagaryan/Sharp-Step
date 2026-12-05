"""Show actual motor RGBs of the same maneuver on two camera phases."""
from pathlib import Path
import json
import subprocess
import numpy as np
from PIL import Image, ImageDraw, ImageFont

root=Path(__file__).resolve().parent
route="edge-confirm-01"
branch="right"
panels=[]
for arm in ("S0","S6"):
    folder=root/"cases"/f"{route}-{branch}-{arm}-stop"
    rows=json.loads((folder/"vision/camera.json").read_text())["frames"]
    with np.load(folder/"vision/motor-rgb.npz") as data:
        np.testing.assert_array_equal(data["frame_id"],np.arange(102))
        panels.append((data["enhanced_rgb"],rows))
font="/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
boldfont="/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
small=ImageFont.truetype(font,14);regular=ImageFont.truetype(font,16)
bold=ImageFont.truetype(boldfont,20);headline=ImageFont.truetype(boldfont,25)
words={"go":"зелёный","stop":"красный","unknown":"не распознан"}
proc=subprocess.Popen(["ffmpeg","-v","error","-y","-f","rawvideo","-pixel_format","rgb24","-video_size","1000x462",
    "-framerate","30","-i","-","-c:v","libx264","-threads","1","-preset","fast","-crf","17","-pix_fmt","yuv420p","-movflags","+faststart",str(root/"camera-phase-motor.mp4")],stdin=subprocess.PIPE)
try:
    for i in range(102):
        image=Image.new("RGB",(1000,462),"#f6f7f5");draw=ImageDraw.Draw(image)
        draw.text((16,9),"Момент экспозиции и остановка Go2 в симуляторе",font=headline,fill="#152f33")
        draw.text((16,45),f"Кадр {i:03d} · Один внешний красный сигнал в 1,7853 с · Обе системы используют только датчики",font=regular,fill="#36535a")
        for j,(rgb,rows) in enumerate(panels):
            x=16+492*j
            r=rows[i]
            draw.text((x,78),("Исходная фаза камеры","Съёмка на 6 мс позже")[j],font=bold,fill="#152f33")
            image.paste(Image.fromarray(rgb[i]).resize((480,270),Image.Resampling.BILINEAR),(x,110))
            draw.text((x,389),f"Открыт в {r['open_s']:.4f}…{r['close_s']:.4f} с   ·   {words[r['decision']]}".replace('.',','),font=regular,fill="#152f33")
            draw.text((x,413),f"Скорость в команде приводного цикла {r['ack_forward_m_s']:.2f} м/с".replace('.',','),font=regular,fill="#36535a")
        draw.text((16,442),"Показаны полностью полученные приводом RGB. Сопоставлены одинаковые номера кадров, времена экспозиций указаны выше.",font=small,fill="#47666b")
        proc.stdin.write(image.tobytes())
finally:
    proc.stdin.close()
    if proc.wait():raise RuntimeError("video encoding failed")
