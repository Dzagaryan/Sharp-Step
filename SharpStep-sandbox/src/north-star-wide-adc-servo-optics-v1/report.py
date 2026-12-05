"""Readable summary with each geometric denominator and both kinds of track loss."""
import argparse
from pathlib import Path
import json

HERE=Path(__file__).resolve().parent


def read(path):
    return json.loads(path.read_text())


def number(x, places=3):
    return '—' if x is None else f'{x:.{places}f}'


def make(out):
    old=read(out/'history.json')
    assigned=read(HERE.parent/'north-star-wide-adc-servo-integration-dev-v1/design.json')
    files=sorted((out/'pairs').glob('*.json'))
    rows=[read(f) for f in files]
    n=old['primary']['counts'];tail=old['tail']['counts']
    text=['# Трекинг ближних статических объектов широкой камерой Go2',
          f"В старом S-проходе на anticipate-01 все пять последовательных окон дали опоры. Из {n['initial']} углов пола и двух неподвижных ограждений на глубине до метра {n['geometric']} сохранили видимость во все 12 кадров, а {n['sharp']} удалось провести даже по резкому видео с установленной точностью. В отдельном хвосте f60–71 — {tail['sharp']} резких трека из {tail['initial']} исходных. [Исходная проверка](history.json)",
          'Для нового парного прохода на каждом окне S8 задаёт углы в координатах мира. В обеих реально пройденных траекториях скорер проецирует эти же точки с измеренной калибровкой 220,8 px. Три координаты движущейся цели задают истинное перекрытие ограждений. Никакие точки самой цели в статическую метрику не попадают. Единица ошибки — пиксель прежней камеры при ширине 192, или 1,6 пикселя новой камеры при ширине 384. Этот коэффициент задан отношением фокусных расстояний. [Протокол и пороги](REGISTRATION.md)',
          '## Покрытие и ошибка 12-кадрового LK',
          '| Старт и сравнение | Окна с опорой / 5 | Кандидаты → видимы в обеих → резкие в обеих | Выход и камера | EPE | Удержание | EPE с потерей видимости | Удержание со всеми потерями |',
          '|---|---:|---:|---|---:|---:|---:|---:|']
    for z in rows:
        a=list(z['primary']['arms']);c=z['primary']['counts'];lab=z['route']+' '+a[0]+'/'+a[1]
        for arm in a:
            for mode in ('raw','post'):
                q=z['primary']['arms'][arm][mode]
                text.append(f"| {lab} | {c['supported']}/5 | {c['initial']} → {c['geometric']} → {c['sharp']} | {arm} {mode} | "+' | '.join(number(q[k]['window_mean']) for k in ['epe','retention','all_epe','all_retention'])+' |')
    text+=['В таблице окна имеют равный вес. Условный EPE и удержание используют одно и то же пересечение резких треков у обеих камер. Для двух последних столбцов исходная точка, потерявшая геометрическую видимость, связь с поверхностью или резкий трек на своём пути, получает EPE=2 и удержание 0. Пустая оценка обозначена прочерком. В досье также сохранены поточечные средние, уникальные координаты мира в пределах окна и маски видимости.',
           '## Фотометрия собственного оптического центра',
           '| Старт и камера | RAW full / crop8, 72 кадра | Photon full / crop8, 72 кадра | RAW full / crop8, 60 основных | Photon full / crop8, 60 основных |',
           '|---|---:|---:|---:|---:|']
    seen=set()
    for z in rows:
        for arm,value in z['photo'].items():
            pair=(z['route'],arm)
            if pair in seen:continue
            seen.add(pair)
            metrics=[number(value[k]['full'][which],2)+' / '+number(value[k]['crop8'][which],2) for which in ['all72','first60'] for k in ['raw','post']]
            text.append('| '+' '.join(pair)+' | '+' | '.join(metrics)+' |')
    text+=['Резкий RGB включает пол, ограждения и движущуюся цель при измеренных положениях обоих тел. Истинная освещённость и сила шума не меняют эталон отражательной способности. При разных исходах управления истинный ракурс у каждой камеры свой.',
           '## Окна и причины потери',
           '| Старт, сравнение | Кадры | Стартовых точек | Общая видимость | Общая резкая опора | По камерам, число потерь из-за выхода за границу / смены поверхности / расхождения глубины |',
           '|---|---:|---:|---:|---:|---|']
    for z in rows:
        a=list(z['primary']['arms'])
        for w in z['windows']:
            reason=[]
            for k in a:
                lost=w['arms'][k]['geometry_loss'];reason.append(k+' '+ '/'.join(str(lost.get(j,0)) for j in ['field','surface','depth']))
            text.append(f"| {z['route']} {a[0]}/{a[1]} | {w['first']}–{w['first']+11} | {w['initial']} | {w['common_visible']} | {w['common_sharp']} | "+', '.join(reason)+' |')
    text+=['Значения EPE и PSNR на одном открытом пилоте описывают именно эти траектории. Оценку физического наведения и возраста реального моторного подтверждения содержит основной опыт. [Нативная серия](../north-star-wide-adc-servo-integration-dev-v1/REGISTRATION.md) · [Маршрутные досье](pairs)']
    (out/'README.md').write_text('\n\n'.join(text).replace('|\n\n|','|\n|')+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,default=HERE);make(p.parse_args().out)
