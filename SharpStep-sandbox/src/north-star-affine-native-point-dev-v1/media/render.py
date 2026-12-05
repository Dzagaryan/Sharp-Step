"""Render the first registered prospective route from actual single-point control logs."""
import json
from pathlib import Path
import subprocess

import numpy as np
from PIL import Image, ImageDraw, ImageFont


HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
ROUTE = "fixed-point-new-01"
PANEL = 576
HEIGHT = 552
TOP = 77
SCALE = PANEL / 384
LIGHT = "#e6ebef"
MUTED = "#abb9c4"
GREEN = "#49edb6"
PINK = "#ff83bd"
ORANGE = "#ffb37c"
FONT_DIR = Path("/usr/share/fonts/truetype/dejavu")


def font(size, bold=False, mono=False):
    name = "DejaVuSansMono" if mono else "DejaVuSans"
    return ImageFont.truetype(str(FONT_DIR / (name + ("-Bold" if bold else "") + ".ttf")), size)


TITLE, HEAD, BODY, SMALL, NUM = font(24, True), font(18, True), font(16), font(14), font(16, mono=True)


def load_case(arm):
    name = f"{ROUTE}-{arm}"
    case = ROOT / "cases" / name
    with np.load(case / "vision/frames.npz") as saved:
        frames = saved["enhanced"]
    events = json.loads((case / "events.json").read_text())
    scores = json.loads((ROOT / "scores" / (name + ".json")).read_text())
    used = {a["selected"]: a for a in events["acts"] if a["selected"] is not None}
    rows = {r["frame_id"]: r for r in scores["rows"]}
    assert frames.shape == (72, 216, 384, 3) and set(rows) == set(range(len(frames)))
    for i, act in used.items():
        assert rows[i]["act"] == act["tick"]
        if act["point"]:
            assert rows[i]["xy"] == act["point"]["xy"] and act["point"]["id"] == i
    return frames, used, rows


def markers(draw, estimate, truth, project):
    if truth is not None:
        x, y = project(*truth)
        draw.ellipse((x-6, y-6, x+6, y+6), outline="#251b23", width=4)
        draw.ellipse((x-6, y-6, x+6, y+6), outline=PINK, width=2)
    if estimate is not None:
        x, y = project(*estimate)
        for color, width in (("#1b201e", 4), (GREEN, 2)):
            draw.line([(x-6, y), (x+6, y)], fill=color, width=width)
            draw.line([(x, y-6), (x, y+6)], fill=color, width=width)


def draw_case(page, draw, offset, title, data, i):
    frames, used, rows = data
    row, event = rows[i], used.get(i)
    point = event["point"] if event else None
    xy = point["xy"] if point else None
    truth = row["center_truth"]
    frame = Image.fromarray(frames[i])
    draw.text((offset+15, 48), title, font=HEAD, fill=LIGHT)
    page.paste(frame.resize((PANEL, 324), Image.Resampling.BILINEAR), (offset, TOP))
    markers(draw, xy, truth, lambda x, y: (offset+(x+.5)*SCALE, TOP+(y+.5)*SCALE))

    # Fixed crop chosen from the consumer's own initial 2D query, common to both arms.
    x0, y0 = map(round, rows[0]["xy"])
    left, top = x0-12, y0-12
    tile = frame.crop((left, top, left+25, top+25)).resize((125, 125), Image.Resampling.NEAREST)
    inset_x, inset_y = offset+PANEL-138, TOP+12
    draw.rectangle((inset_x-2,inset_y-2,inset_x+126,inset_y+126), fill="#1c242b")
    page.paste(tile, (inset_x, inset_y))
    markers(draw, xy, truth, lambda x, y: (inset_x+(x-left+.5)*5, inset_y+(y-top+.5)*5))
    draw.rectangle((inset_x, inset_y+125, inset_x+124, inset_y+146), fill="#1c242b")
    draw.text((inset_x+7, inset_y+126), "Фрагмент ×5", font=SMALL, fill=LIGHT)

    age = row["common_ms"]
    error = row["act_error_px"]
    draw.text((offset+15, 412), "Кадр → привод", font=BODY, fill=MUTED)
    draw.text((offset+209, 412), "—" if age is None else f"{age:.2f} мс",
              font=NUM, fill=ORANGE if age is not None and age > 1000/30 else LIGHT)
    draw.text((offset+15, 439), "Ошибка на приводе", font=BODY, fill=MUTED)
    draw.text((offset+209, 439), "—" if error is None else f"{error:.3f} px384", font=NUM, fill=LIGHT)
    if event:
        draw.text((offset+359, 413), f"Такт {event['tick']:03}", font=NUM, fill=LIGHT)


def main():
    streams = [load_case(arm) for arm in ("lk", "affine")]
    assert streams[0][2][0]["xy"] == streams[1][2][0]["xy"]
    out = HERE / "go2-fixed-point.mp4"
    command = ["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24",
               "-video_size", f"{2*PANEL}x{HEIGHT}", "-r", "30", "-i", "pipe:0", "-an",
               "-c:v", "libx264", "-threads", "2", "-preset", "medium", "-crf", "17",
               "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(out)]
    with subprocess.Popen(command, stdin=subprocess.PIPE) as proc:
        for i in range(72):
            page = Image.new("RGB", (2*PANEL, HEIGHT), "#141d24")
            draw = ImageDraw.Draw(page)
            draw.text((15, 8), "Go2 в симуляторе  /  Удержание одной точки", font=TITLE, fill=LIGHT)
            draw.text((868, 15), f"30 FPS   кадр {i+1:02}/72", font=NUM, fill=MUTED)
            for index, label in enumerate(("Штатный трекер LK", "Локальная аффинная модель")):
                draw_case(page, draw, index*PANEL, label, streams[index], i)
            draw.line((PANEL, 47, PANEL, 461), fill="#586771", width=1)
            draw.line((15, 474, 2*PANEL-15, 474), fill="#45535d")
            draw.text((15, 483), "+  Оценка трекера", font=HEAD, fill=GREEN)
            draw.text((244, 483), "○  Проекция точки при экспозиции", font=HEAD, fill=PINK)
            draw.text((15, 519), "Два замкнутых прогона из одного старта. Камера 384×216, выдержка 8 мс, привод 50 Гц.", font=BODY, fill=MUTED)
            proc.stdin.write(page.tobytes())
        proc.stdin.close()
        if proc.wait() != 0:
            raise RuntimeError("ffmpeg could not encode the native comparison")


if __name__ == "__main__":
    main()
