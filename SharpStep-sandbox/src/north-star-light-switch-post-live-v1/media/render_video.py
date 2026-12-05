"""Create a review video of the recorded GS8 camera signal and the receiver's own RGB."""
import json
from pathlib import Path
import subprocess

import numpy as np
from PIL import Image, ImageDraw, ImageFont

HERE = Path(__file__).resolve().parent
RUN = HERE.parent
D = json.loads((RUN/"design.json").read_text())
FONT = ImageFont.truetype("DejaVuSans.ttf", 14)
BOLD = ImageFont.truetype("DejaVuSans-Bold.ttf", 17)
WIDTH, HEIGHT = 820, 338
out = HERE/"go2-rgb-live.mp4"
cmd = ["ffmpeg","-y","-loglevel","error","-f","rawvideo","-vcodec","rawvideo",
       "-pix_fmt","rgb24","-s",f"{WIDTH}x{HEIGHT}","-r","30","-i","-",
       "-an","-c:v","libx264","-threads","1","-preset","fast","-crf","15","-pix_fmt","yuv420p",
       "-movflags","+faststart",str(out)]
checks = []
with subprocess.Popen(cmd, stdin=subprocess.PIPE) as enc:
    for route, direction in (("light-switch-01","right"),("light-switch-04","right")):
        spec=next(c for c in D["clips"] if c["clip_id"]==route)
        case=RUN/"cases"/f"{route}-{direction}-F8-stop"/"vision"
        meta=json.loads((case/"camera.json").read_text())["frames"]
        with np.load(case/"camera.npz") as capture, np.load(case/"motor-rgb.npz") as receiver:
            raw=capture["raw_rgb"]
            rgb=receiver["enhanced_rgb"]
            assert np.array_equal(receiver["frame_id"],np.arange(len(meta)))
            assert np.array_equal(rgb,capture["enhanced_rgb"]) and len(rgb)==len(raw)==len(meta)==102
            changed=0
            for i,frame in enumerate(meta):
                assert frame["frame_id"]==i and frame["ack_native_s"] is not None
                canvas=Image.new("RGB",(WIDTH,HEIGHT),(245,246,246))
                draw=ImageDraw.Draw(canvas)
                t=frame["center_s"]; signal=t>=spec["signal_s"]; change=spec["light_switch_s"]
                light="слабый" if (spec["light_before"] if t<change else spec["light_after"])==50 else "яркий"
                header=f"Go2 в симуляторе   ·   маршрут {route[-2:]}   ·   кадр {i:03d}   ·   {t:.3f} с"
                draw.text((15,8),header,fill="#253648",font=BOLD)
                draw.text((15,39),"Камера   ·   исходный RGB",fill="#33445c",font=FONT)
                draw.text((421,39),"Photon   ·   RGB, полученный приводом",fill="#33445c",font=FONT)
                canvas.paste(Image.fromarray(raw[i]),(15,62))
                canvas.paste(Image.fromarray(rgb[i]),(421,62))
                changed+=int(np.any(raw[i]!=rgb[i]))
                decision={"stop":"STOP", "go":"GO", "unknown":"не определён"}.get(frame["decision"],frame["decision"])
                draw.text((15,287),f"Свет сцены в центре кадра: {light}     ·     Внешний сигнал: {'STOP' if signal else 'GO'}     ·     Детектор: {decision}",fill="#273a4c",font=FONT)
                draw.text((15,311),f"Обе картинки из одной экспозиции 8 мс   ·   Принят приводом в {frame['ack_native_s']:.3f} с   ·   384×216, 30 Гц",fill="#4c5e70",font=FONT)
                enc.stdin.write(canvas.tobytes())
            checks.append(dict(route=route,frames=len(meta),exact_records_received=len(meta),modified_rgb_frames=changed,
                               light_change_s=change,world_stop_s=spec["signal_s"]))
    enc.stdin.close()
    if enc.wait()!=0:
        raise RuntimeError("Video encoder failed")
(HERE/"sources.json").write_text(json.dumps(checks,indent=2)+"\n")
