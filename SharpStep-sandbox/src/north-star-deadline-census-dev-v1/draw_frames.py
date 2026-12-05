"""Равновероятное назначение одного кадра на каждое независимое состояние одинаковой длины."""
import argparse
import hashlib
import json
import random
from pathlib import Path


def draw(routes, seed, frames):
    if frames<1 or not routes or len(routes)!=len(set(routes)):
        raise ValueError('Проверьте число кадров и уникальность идентификаторов стартов')
    rows=[]
    for route in sorted(routes):
        # Кодирование JSON сохраняет границы полей. Порядок остальных маршрутов не влияет.
        key=json.dumps([seed,route,'uniform-frame-v1'],ensure_ascii=False,separators=(',',':')).encode()
        stream=random.Random(int.from_bytes(hashlib.sha256(key).digest(),'big'))
        rows.append(dict(route=route,eligible_frames=frames,frame_id=stream.randrange(frames),selection_probability=1/frames))
    return rows


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('manifest',type=Path,help='JSON-массив заранее назначенных строк ID')
    ap.add_argument('--seed',type=int,required=True)
    ap.add_argument('--frames',type=int,required=True)
    a=ap.parse_args()
    print(json.dumps(draw(json.loads(a.manifest.read_text()),a.seed,a.frames),ensure_ascii=False,indent=2))
