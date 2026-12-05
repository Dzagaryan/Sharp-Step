"""Render two visual-servo comparisons directly from the RGB read by the controllers."""
import hashlib
import json
import subprocess
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

HERE=Path(__file__).resolve().parent
RUN=HERE.parent
W, H=1200, 486
SCALE=1.5
INK=(236,241,245)
MUTED=(167,185,198)
BG=(25,34,43)
GREEN=(60,243,159)
CYAN=(61,211,255)
AMBER=(255,199,107)
FONTS=Path("/usr/share/fonts/truetype/dejavu")
def font(size,bold=False):
    return ImageFont.truetype(str(FONTS/("DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf")), size)
TITLE=font(23,True)
LARGE=font(18,True)
SMALL=font(15)
def read(p):
    return json.loads(p.read_text())
def dot(x):
    return f"{x:.2f}".replace(".",",")
def run():
    cmd=["ffmpeg","-v","error","-y","-f","rawvideo","-pix_fmt","rgb24","-s",f"{W}x{H}",
         "-r","30","-i","-","-an","-c:v","libx264","-threads","1","-preset","veryfast","-crf","17",
         "-pix_fmt","yuv420p","-movflags","+faststart",str(HERE/"go2-actor-time.mp4")]
    proc=subprocess.Popen(cmd,stdin=subprocess.PIPE)
    records=[]
    for case,title in (("centroid-prospect-02","Новый старт 02"),("anticipate-04","Открытый старт 04")):
        seq=[]
        for arm in ("hold","linear"):
            path=RUN/"cases"/(case+"-"+arm)
            with np.load(path/"vision/motor-rgb.npz") as z:
                ids=z["frame_id"];rgb=z["rgb"]
            with np.load(path/"vision/frames.npz") as z:
                assert np.array_equal(ids,np.arange(72)) and np.array_equal(rgb,z["enhanced"][ids])
            acts={a["selected"]:a for a in read(path/"events.json")["acts"] if a["selected"] is not None}
            scores=read(RUN/"scores"/(case+"-"+arm+".json"))["frames"]
            assert all(acts[int(i)]["tick"]==scores[int(i)]["motor_tick"] for i in ids)
            seq.append((rgb,scores))
            records.append({"case":case,"arm":arm,"rgb_sha256":hashlib.sha256(rgb).hexdigest(),
                            "motor_frames":len(rgb),"frames_with_target_at_actuator":sum(f["at_use_area"]>=25 for f in scores)})
        for i in range(72):
            canvas=Image.new("RGB",(W,H),BG);d=ImageDraw.Draw(canvas)
            d.text((16,10),title,font=TITLE,fill=INK)
            d.text((W-260,15),f"Go2  ·  30 кадров/с  ·  кадр {i:02d}",font=SMALL,fill=MUTED)
            for j,((rgb,scores),label) in enumerate(zip(seq,("Последняя координата","Прогноз по двум кадрам"),strict=True)):
                x=16+j*592;y=75;row=scores[i]
                d.text((x,46),label,font=LARGE,fill=INK)
                im=Image.fromarray(rgb[i]).resize((576,324),Image.Resampling.BILINEAR)
                layer=ImageDraw.Draw(im)
                for kind,uv in (("target",row["source_projected_uv"]),("used",row["working"])):
                    if uv is None:continue
                    u,v=[round(SCALE*(coord+.5)-.5) for coord in uv]
                    if kind=="target":layer.ellipse((u-8,v-8,u+8,v+8),outline=GREEN,width=3)
                    else:layer.line((u-6,v,u+6,v),fill=CYAN,width=2);layer.line((u,v-6,u,v+6),fill=CYAN,width=2)
                canvas.paste(im,(x,y))
                err=row["err_working"]
                if row["source_projected_uv"] is None:state="Цель вне видимости в такте действия"
                elif err is None:state="Центр цели не распознан"
                else:state=f"Ошибка по горизонтали  {dot(err)} px"
                d.text((x,y+330),state,font=SMALL,fill=AMBER if err is None else INK)
                d.text((x,y+353),f"Центр кадра → привод  {dot(row['common_ms'])} мс",font=SMALL,fill=MUTED)
            d.ellipse((17,463,28,474),outline=GREEN,width=2)
            d.text((38,457),"Цель в такте действия по геометрии симулятора",font=SMALL,fill=MUTED)
            d.text((610,455),"+",font=LARGE,fill=CYAN)
            d.text((634,457),"Координата, использованная для управления",font=SMALL,fill=MUTED)
            proc.stdin.write(canvas.tobytes())
            if case=="anticipate-04" and i==58:canvas.save(HERE/"loss-of-visibility.png")
    proc.stdin.close()
    if proc.wait():raise RuntimeError("ffmpeg failed")
    (HERE/"inputs.json").write_text(json.dumps(records,indent=2)+"\n")
if __name__=="__main__": run()
