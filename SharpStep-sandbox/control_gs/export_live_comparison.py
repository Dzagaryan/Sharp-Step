"""Encode the complete measured route showing the same live camera input before and after filtering."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess

import numpy as np
from PIL import Image, ImageDraw, ImageFont


def main(root, case):
    vision = root / "cases" / case / "vision"
    wall = json.loads((vision / "wall-clock.json").read_text())
    photos = json.loads((vision / "photon-stages.json").read_text())["frames"]
    with np.load(vision / "photon-rgb.npz") as arrays:
        raw, enhanced = arrays["noisy_rgb"], arrays["enhanced_rgb"]
    rows = json.loads((vision / "controller.json").read_text())["rows"]
    n = len(raw)
    assert n == len(enhanced) == len(photos) == 900
    font_path = Path("/usr/share/fonts/truetype/dejavu")
    title = ImageFont.truetype(str(font_path / "DejaVuSans-Bold.ttf"), 20)
    label = ImageFont.truetype(str(font_path / "DejaVuSans.ttf"), 16)
    small = ImageFont.truetype(str(font_path / "DejaVuSans.ttf"), 14)
    canvas = Image.new("RGB", (800, 332), "#17202a")
    fixed = ImageDraw.Draw(canvas)
    fixed.text((12, 8), "Go2 в симуляторе", font=title, fill="white")
    fixed.text((269, 12), "Глобальный затвор   ·   384×216   ·   30 кадров/с", font=label, fill="#cfdae5")
    fixed.text((12, 47), "Вход камеры", font=label, fill="white")
    fixed.text((404, 47), "После обработки", font=label, fill="white")
    output = root / "live-input-output.mp4"
    temporary = root / "live-input-output.partial.mp4"
    encoder = subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pixel_format", "rgb24",
                                "-video_size", "800x332", "-framerate", "30", "-i", "pipe:0", "-an",
                                "-c:v", "libx264", "-threads", "1", "-pix_fmt", "yuv420p", "-preset", "fast",
                                "-crf", "15", "-movflags", "+faststart", str(temporary)], stdin=subprocess.PIPE)
    try:
        with encoder.stdin as stream:
            for i, (source, restored, frame, action) in enumerate(zip(raw, enhanced, photos, wall["frames"], strict=True)):
                assert frame["frame_id"] == action["frame_id"] == i
                assert hashlib.sha256(source).hexdigest() == frame["noisy_rgb_sha256"]
                assert hashlib.sha256(restored).hexdigest() == frame["enhanced_rgb_sha256"]
                page = canvas.copy()
                page.paste(Image.fromarray(source), (12, 71))
                page.paste(Image.fromarray(restored), (404, 71))
                age = action["scheduled_center_to_use_ms"]
                if age is not None:
                    use = f"до приводов {age:.1f} мс"
                elif rows[i]["status"] == "target_lost":
                    use = "ориентир потерян"
                else:
                    use = "без привязки к приводам"
                footer = f'Кадр {i+1:03d}/900     Время {action["sim_center_s"]:05.2f} с     Выдержка {frame["exposure_ms"]} мс     {use}'
                ImageDraw.Draw(page).text((12, 302), footer.replace(".", ","), fill="white", font=small)
                stream.write(page.tobytes())
        if encoder.wait() != 0:
            raise RuntimeError("Video encoder exited before completing the stream")
        temporary.replace(output)
    finally:
        if encoder.poll() is None:
            encoder.kill()
            encoder.wait()
        temporary.unlink(missing_ok=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1] / "runs/north-star-sustained-live-v1")
    parser.add_argument("--case", default="sustain-01-motion_c-photon_c")
    args = parser.parse_args()
    main(args.root, args.case)
