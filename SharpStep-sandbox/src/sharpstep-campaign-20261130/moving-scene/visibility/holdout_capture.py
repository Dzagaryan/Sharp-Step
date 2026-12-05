from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import json
import importlib.util

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location('paired_panel_capture',HERE.parent/'capture.py')
capture = importlib.util.module_from_spec(spec)
spec.loader.exec_module(capture)


def run(job):
    capture.run(job)


if __name__ == '__main__':
    cases = json.loads((capture.SRC/'design.json').read_text())['clips'][15:30]
    assert [int(r['clip_id']) for r in cases] == list(range(16,31))
    with ProcessPoolExecutor(4) as pool:
        list(pool.map(run,[(cases[i::4],core) for i,core in enumerate((16,18,20,22))]))
