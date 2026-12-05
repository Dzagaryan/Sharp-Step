"""Generate a 1x three-column film from actual RGB and frame/motor receipts of the first registered triplet."""
import hashlib
import json
from pathlib import Path
import subprocess

import numpy as np
from PIL import Image, ImageDraw, ImageFont

HERE = Path(__file__).resolve().parent
CASES = HERE.parent / "north-star-preview-forks-v1" / "cases"
W, H = 1200, 390
REG = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
BOLD = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
def font(size, bold=False):
    return ImageFont.truetype(BOLD if bold else REG, size)
def read(p):
    return json.loads(p.read_text())

def recording(branch, label):
    p = CASES / ("fork-01-" + branch)
    with np.load(p/"vision/photon-rgb.npz") as z:
        rgb = z["enhanced_rgb"]
    stages = read(p/"vision/photon-stages.json")["frames"]
    w = read(p/"vision/wall-clock.json")["frames"]
    events = read(p/"preview-events.json")["events"]
    received = next(r for r in events if r["kind"]=="observer_received")
    applied = next(r for r in events if r["kind"]=="motor_written")
    assert rgb.shape==(90,216,384,3)
    for i, fr in enumerate(rgb):
        assert hashlib.sha256(fr).hexdigest() == stages[i]["enhanced_rgb_sha256"]
        assert stages[i]["frame_id"] == w[i]["frame_id"] == i
    return label, rgb, stages, w, received["sim_s"], applied["sim_s"], received["packet"]["end_sim_s"]

def main():
    data = [recording(b,l) for b,l in (("positive","Поворот +0,85 рад/с"),("hold","Прямой ход"),("negative","Поворот −0,85 рад/с"))]
    for i in range(36):
        assert all(np.array_equal(data[0][1][i], v[1][i]) for v in data[1:])
    target = HERE/"preview-simulator.mp4"
    process = subprocess.Popen(["ffmpeg","-v","error","-y","-f","rawvideo","-pix_fmt","rgb24","-s",f"{W}x{H}","-r","30","-i","-","-an","-threads","1","-c:v","libx264","-crf","16","-preset","fast","-pix_fmt","yuv420p","-movflags","+faststart",str(target)],stdin=subprocess.PIPE)
    f_title, f_label, f_info = font(21, True), font(17, True), font(14)
    for i in range(90):
        canvas=Image.new("RGB",(W,H),"#101820"); pen=ImageDraw.Draw(canvas)
        center=data[0][3][i]["sim_center_s"]
        text="Общая предыстория" if center < data[0][4] else "План уже у камеры" if center < data[0][5] else "Команда исполняется" if center < data[0][6] else "Команда завершена"
        pen.text((16,10),"Go2  /  Три исполнения из одного состояния",font=f_title,fill="#f3f6f9")
        pen.text((16,42),"Исходные записи PhysX    •    улучшенный RGB, 384 × 216    •    30 кадров/с, скорость 1×",font=f_info,fill="#c7d3dd")
        pen.text((788,12),f"Кадр {i:02d}     Центр {center:.3f} с",font=f_label,fill="#f3f6f9")
        pen.text((788,39),text,font=f_label,fill="#83dab8")
        for col,(label,arr,st,wall,*_) in enumerate(data):
            x=16+392*col
            pen.text((x,80),label,font=f_label,fill="#e8edf1")
            canvas.paste(Image.fromarray(arr[i]),(x,109))
            age=wall[i]["scheduled_center_to_use_ms"]
            timing=(f"До привода {age:.2f} мс" if age is not None else "Наблюдение" if i<36 else "Кадр не использован")
            pen.text((x,333),f"Выдержка {st[i]['exposure_ms']} мс     {timing}",font=f_info,fill="#e0e7ec")
        pen.text((16,365),"План получен в 1,140 с. Выбор затвора кадра 36 в 1,195 с. Начало команды на приводе в 1,200 с.",font=f_info,fill="#81cfb1")
        process.stdin.write(canvas.tobytes())
    process.stdin.close()
    if process.wait():
        raise RuntimeError("Video encoding failed")

if __name__=="__main__":
    main()
