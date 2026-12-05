"""Distinguish the 30 Hz acquired video corpus from actual consecutive motor-facing frame IDs."""
import argparse,json
from pathlib import Path
ROOT=Path(__file__).resolve().parent
def read(p):return json.loads(p.read_text())
def make(folder):
    data={}
    for f in sorted((folder/'records').glob('*.json')):
        r=read(f);ids=set(r['motor_ids'])
        complete=[first for first in range(0,72,12) if set(range(first,first+12))<=ids]
        data[f.stem]=dict(acquired=72,used=len(ids),used_first60=sum(i<60 for i in ids),missing=sorted(set(range(72))-ids),
                          complete_primary_windows=[i for i in complete if i<60],tail_complete=60 in complete)
    m=sum(x['used'] for x in data.values());n=72*len(data)
    allwins=sum(len(v['complete_primary_windows']) for v in data.values())
    out=['# Какие изображения приводу действительно удалось получить',
         f'Для оптических PSNR и 12-кадровых треков оценены все {n} отснятых кадров. Реальный привод успел использовать {m}/{n}. Из {5*len(data)} основных 12-кадровых последовательностей {allwins} целиком присутствуют среди реально полученных кадров. Пропуск одного из 12 кадров означает, что штатный показатель трекинга относится к снятому видео; такую последовательность привод целиком не увидел.',
         '| Старт, материал, камера | Использовано из 72 | Использовано из 60 | Непрерывные 12-кадровые окна из 5 | Использован весь хвост | Пропущенные frame_id |','|---|---:|---:|---:|---|---|']
    for n,v in data.items():
        out.append(f"| {n} | {v['used']} | {v['used_first60']} | {len(v['complete_primary_windows'])} | {'да' if v['tail_complete'] else 'нет'} | {', '.join(map(str,v['missing'])) or '—'} |")
    (folder/'MOTOR-COVERAGE.md').write_text('\n\n'.join(out).replace('|\n\n|','|\n|')+'\n')
    (folder/'motor-coverage.json').write_text(json.dumps(data,indent=2)+'\n')
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,default=ROOT);v=p.parse_args();make(v.out)
