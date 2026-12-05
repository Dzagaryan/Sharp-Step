"""Show the two genuinely executed detector policies on the known engineering control."""
from pathlib import Path
import json
import subprocess
import numpy as np
from PIL import Image, ImageDraw, ImageFont
root=Path(__file__).resolve().parent
s=json.loads((root/"design.json").read_text())["clips"][0]
streams=[]
for arm in ("S","E"):
    p=root/"cases"/f"window-02-right-{arm}-stop"
    with np.load(p/"vision/motor-rgb.npz") as f:
        np.testing.assert_array_equal(f["frame_id"],np.arange(102))
        rgb=f["enhanced_rgb"]
    rows=json.loads((p/"vision/camera.json").read_text())["frames"]
    with np.load(p/"body-truth.npz") as f:
        t=f["time_s"]
        x=f["root_pos_w"][:,0]
    streams.append((rgb,rows,t,x))
text_font="/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
bold_font="/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
normal=ImageFont.truetype(text_font,16);bold=ImageFont.truetype(bold_font,21)
headline=ImageFont.truetype(bold_font,24);small=ImageFont.truetype(text_font,14)
labels={"go":"зелёный","stop":"красный","unknown":"не распознан"}
width,height=1000,474
with subprocess.Popen(["ffmpeg","-v","error","-y","-f","rawvideo","-pixel_format","rgb24","-video_size",f"{width}x{height}",
     "-framerate","30","-i","-","-c:v","libx264","-threads","1","-preset","fast","-crf","17","-pix_fmt","yuv420p","-movflags","+faststart",str(root/"anchor-motor-comparison.mp4")],stdin=subprocess.PIPE) as video:
    for i in range(102):
        img=Image.new("RGB",(width,height),"#f6f7f5");d=ImageDraw.Draw(img)
        d.text((16,9),"Что изменил краевой детектор на известном повороте Go2",font=headline,fill="#152f33")
        d.text((16,45),f"Кадр {i:03d} · 30 FPS · Кадр смены света 55 · Одинаковые стартовые условия и программа движения",font=normal,fill="#36535a")
        for col,(rgb,rows,t,x) in enumerate(streams):
            left=16+492*col;row=rows[i]
            d.text((left,78),("Исходный детектор","Детектор с проверкой края")[col],font=bold,fill="#152f33")
            img.paste(Image.fromarray(rgb[i]).resize((480,270),Image.Resampling.BILINEAR),(left,110))
            vx=row["ack_forward_m_s"]
            message=f"Решение — {labels[row['decision']]}   ·   Команда {vx:.2f} м/с".replace(".",",")
            d.text((left,390),message,font=normal,fill="#152f33")
            at=row["ack_native_s"]
            value="до смены света" if at<s["signal_s"] else (f"Смещение корпуса по X после сигнала {100*(np.interp(at,t,x)-np.interp(s['signal_s'],t,x)):+.2f} см").replace(".",",")
            d.text((left,418),value,font=normal,fill="#36535a")
        d.text((16,451),"Показан RGB, фактически полученный контроллером. Этот поворот использовался при разработке порога.",font=small,fill="#47666b")
        video.stdin.write(img.tobytes())
    video.stdin.close()
    if video.wait():raise RuntimeError("video encoding failed")
