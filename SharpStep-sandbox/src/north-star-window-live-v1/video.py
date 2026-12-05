"""Compare two actual motor-received image sequences for the medium-speed Go2."""
from pathlib import Path
import json
import subprocess
import numpy as np
from PIL import Image, ImageDraw, ImageFont

root = Path(__file__).resolve().parent
sources = []
for branch in ("left","right"):
    folder = root/"cases"/f"window-02-{branch}-C-stop"
    with np.load(folder/"vision/motor-rgb.npz") as data:
        np.testing.assert_array_equal(data["frame_id"],np.arange(102))
        rgb = data["enhanced_rgb"]
    rows = json.loads((folder/"vision/camera.json").read_text())["frames"]
    sources.append((rgb,rows))
labels = {"go":"зелёный", "stop":"красный", "unknown":"не распознан"}
font_file = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
bold_file = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
f = ImageFont.truetype(font_file,16)
bold = ImageFont.truetype(bold_file,20)
big = ImageFont.truetype(bold_file,26)
proc = subprocess.Popen(["ffmpeg","-v","error","-y","-f","rawvideo","-pixel_format","rgb24",
    "-video_size","1000x430","-framerate","30","-i","-","-c:v","libx264","-threads","1",
    "-preset","fast","-crf","17","-pix_fmt","yuv420p","-movflags","+faststart",str(root/"stop-on-turn.mp4")],stdin=subprocess.PIPE)
try:
    for i in range(102):
        view=Image.new("RGB",(1000,430),(246,247,245))
        draw=ImageDraw.Draw(view)
        draw.text((16,8),"Go2 · что увидел контроллер при повороте",font=big,fill="#152f33")
        draw.text((16,45),f"Кадр {i:03d} / 101   ·   Центр {(i+.5)/30:.3f} с   ·   Исходная скорость 0,42 м/с",font=f,fill="#324a4d")
        for j,(rgb,rows) in enumerate(sources):
            x=16+j*492
            row=rows[i]
            draw.text((x,77),("Поворот налево","Поворот направо")[j],font=bold,fill="#152f33")
            view.paste(Image.fromarray(rgb[i]).resize((480,270),Image.Resampling.BILINEAR),(x,106))
            v = row["ack_forward_m_s"]
            draw.text((x,385),f"Решение — {labels[row['decision']]}   ·   Команда {v:.2f} м/с".replace(".",","),font=f,fill="#152f33")
        draw.text((16,410),"Внешний свет меняется внутри экспозиции кадра 55. Показаны полные RGB, полученные приводным циклом.",font=ImageFont.truetype(font_file,14),fill="#47666b")
        proc.stdin.write(view.tobytes())
finally:
    proc.stdin.close()
    if proc.wait(): raise RuntimeError("video encoding failed")
