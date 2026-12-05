"""Compose the received RGB from two independent GO/STOP pairs in simulation time."""
import hashlib
import json
from pathlib import Path
import subprocess

import numpy as np
from PIL import Image, ImageDraw, ImageFont

HERE = Path(__file__).resolve().parent
STUDY = HERE.parent
DESIGN = json.loads((STUDY / "design.json").read_text())
FRAME_COUNT = DESIGN["camera_frames"]
ROUTES = [("02", "right"), ("08", "right")]
DECISION = {"unknown": "потеря цели", "go": "GO", "stop": "STOP"}
WHITE, MUTED, BACK = "#ffffff", "#c4d1d9", "#14232e"


def load_pair(route, direction):
    clip = next(c for c in DESIGN["clips"] if c["clip_id"] == "chroma-confirm-" + route)
    arms = []
    for signal in ("go", "stop"):
        base = STUDY / "cases" / f"chroma-confirm-{route}-{direction}-CX8x-{signal}"
        frames = json.loads((base / "vision/camera.json").read_text())["frames"]
        with np.load(base / "vision/motor-rgb.npz") as data:
            order = np.argsort(data["frame_id"])
            assert np.array_equal(data["frame_id"][order], np.arange(FRAME_COUNT))
            rgb = data["enhanced_rgb"][order]
        assert rgb.shape == (FRAME_COUNT, 216, 384, 3)
        for idx, (raw, frame) in enumerate(zip(rgb, frames, strict=True)):
            assert idx == frame["frame_id"]
            assert hashlib.sha256(raw.tobytes()).hexdigest() == frame["consumer_rgb_sha256"]
        arms.append((rgb, frames))
    return clip["signal_s"], arms


def local(value, digits):
    return f"{value:.{digits}f}".replace(".", ",")


def font(name, size):
    return ImageFont.truetype(f"/usr/share/fonts/truetype/dejavu/{name}.ttf", size)


def main():
    pairs = [load_pair(*route) for route in ROUTES]
    regular = font("DejaVuSans", 16)
    small = font("DejaVuSans", 14)
    title = font("DejaVuSans-Bold", 21)
    w, h = 840, 700
    video = HERE / "go-stop.mp4"
    arguments = ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pixel_format", "rgb24",
                 "-video_size", f"{w}x{h}", "-framerate", str(DESIGN["fps"]), "-i", "pipe:0",
                 "-an", "-c:v", "libx264", "-threads", "1", "-preset", "fast", "-crf", "16",
                 "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(video)]
    audits = {route: [] for route, _ in ROUTES}
    with subprocess.Popen(arguments, stdin=subprocess.PIPE) as encoder:
        for i in range(FRAME_COUNT):
            canvas = Image.new("RGB", (w, h), BACK)
            draw = ImageDraw.Draw(canvas)
            draw.text((20, 12), "Что получил контроллер Go2 при GO и STOP", font=title, fill=WHITE)
            draw.text((20, 45), f"Симуляция  ·  кадр {i:03d}/101  ·  30 кадров/с  ·  выдержка 8 мс", font=regular, fill=MUTED)
            draw.text((20, 78), "GO    Панель остаётся зелёной", font=regular, fill=WHITE)
            draw.text((432, 78), "STOP    Панель переключается на красный", font=regular, fill=WHITE)
            for n, ((route, _), (signal_time, arms)) in enumerate(zip(ROUTES, pairs, strict=True)):
                y = 139 + n * 282
                state = "после" if arms[0][1][i]["center_s"] >= signal_time else "до"
                different = int(np.count_nonzero(np.any(arms[0][0][i] != arms[1][0][i], axis=-1)))
                audits[route].append(different)
                draw.text((20, y - 29), f"Поворот {route}   ·   {state} события   ·   различаются {different} из 82 944 пикселей", font=regular, fill=WHITE)
                for col, (rgb, frames) in enumerate(arms):
                    x = 20 + 412 * col
                    frame = frames[i]
                    canvas.paste(Image.fromarray(rgb[i]), (x, y))
                    label = f"Детектор {DECISION[frame['decision']]}    Команда {local(frame['ack_forward_m_s'], 2)} м/с"
                    draw.text((x, y + 220), label, font=small, fill=MUTED)
            draw.text((20, 673), "Полные RGB из моторных квитанций. Подписи и счётчик рассчитаны после исполнения.", font=small, fill=MUTED)
            encoder.stdin.write(canvas.tobytes())
        encoder.stdin.close()
        if encoder.wait():
            raise RuntimeError("ffmpeg failed")
    assert not any(audits["02"]) and any(audits["08"])
    report = {route: {"pairs": len(values), "identical": values.count(0),
                       "first_different": next((i for i, v in enumerate(values) if v), None)}
              for route, values in audits.items()}
    (HERE / "comparison.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
