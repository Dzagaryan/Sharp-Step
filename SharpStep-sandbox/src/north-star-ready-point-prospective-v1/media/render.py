"""Render every scored primary frame of the six-route simulation in registered route order."""
import importlib.util
from pathlib import Path
import subprocess

from PIL import Image, ImageDraw


HERE = Path(__file__).resolve().parent
SHARED = HERE.parents[1] / "north-star-affine-native-point-dev-v1/media/render.py"
spec = importlib.util.spec_from_file_location("point_movie", SHARED)
movie = importlib.util.module_from_spec(spec)
spec.loader.exec_module(movie)
movie.ROOT = HERE.parent


def main():
    w, h = 1152, 556
    filename = HERE / "go2-six-routes.mp4"
    cmd = ["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24",
           "-video_size", f"{w}x{h}", "-r", "30", "-i", "pipe:0", "-an", "-c:v", "libx264",
           "-threads", "2", "-preset", "medium", "-crf", "17", "-pix_fmt", "yuv420p",
           "-movflags", "+faststart", str(filename)]
    with subprocess.Popen(cmd, stdin=subprocess.PIPE) as pipe:
        for route in range(1, 7):
            movie.ROUTE = f"prospective-{route:02d}"
            arms = [movie.load_case("ready-" + name) for name in ("lk", "affine")]
            for i in range(60):
                page = Image.new("RGB", (w,h), "#141d24")
                draw = ImageDraw.Draw(page)
                draw.text((15, 8), f"Go2 в симуляторе  /  Маршрут {route} из 6", font=movie.TITLE, fill=movie.LIGHT)
                draw.text((850, 15), f"30 FPS   кадр {i+1:02} из 60", font=movie.NUM, fill=movie.MUTED)
                for index, title in enumerate(("Штатный трекер LK", "Локальная аффинная модель")):
                    offset = index*movie.PANEL
                    movie.draw_case(page, draw, offset, title, arms[index], i)
                    row = arms[index][2][i]
                    if row["act_truth"] is None:
                        status = "Нет опоры для оценки"
                    elif row["xy"] is None:
                        status = "Координата потеряна"
                    elif row["act_error_px"] > 1.5:
                        status = "Вне допуска 1,5 px"
                    else:
                        status = "В допуске 1,5 px"
                    draw.text((offset+354,441),status,font=movie.SMALL,
                              fill=movie.GREEN if status.startswith("В допуске") else movie.ORANGE)
                draw.line((movie.PANEL,47,movie.PANEL,461),fill="#586771")
                draw.line((15,474,w-15,474),fill="#45535d")
                draw.text((15,483),"+  Оценка трекера",font=movie.HEAD,fill=movie.GREEN)
                draw.text((244,483),"○  Проекция точки при экспозиции",font=movie.HEAD,fill=movie.PINK)
                draw.text((15,520),"Камера 384×216, выдержка 8 мс, привод 50 Гц. Каждый метод управляет своим прогоном.",font=movie.BODY,fill=movie.MUTED)
                pipe.stdin.write(page.tobytes())
        pipe.stdin.close()
        if pipe.wait():
            raise RuntimeError("Failed to encode the six registered routes")


if __name__ == "__main__":
    main()
