"""Render the first registered route for both consumers using the same early scheduling."""
import importlib.util
from pathlib import Path


HERE = Path(__file__).resolve().parent
SOURCE = HERE.parents[1] / "north-star-affine-native-point-dev-v1/media/render.py"
spec = importlib.util.spec_from_file_location("point_movie", SOURCE)
movie = importlib.util.module_from_spec(spec)
spec.loader.exec_module(movie)
movie.ROOT = HERE.parent
movie.HERE = HERE
load_case = movie.load_case


def ready_case(method):
    return load_case("ready-" + method)


if __name__ == "__main__":
    movie.load_case = ready_case
    movie.main()
