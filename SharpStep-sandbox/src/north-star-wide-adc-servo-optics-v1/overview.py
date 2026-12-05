"""Present pairwise contrasts and the single common four-camera support."""
import argparse
from pathlib import Path
import json
import numpy as np

def read(p):return json.loads(p.read_text())
def fmt(v):return '—' if v is None else f'{v:.3f}'
def interval(x):
    value=fmt(x['mean']);ci=x['ci95']
    return value if ci is None else f'{value} [{fmt(ci[0])}, {fmt(ci[1])}]'

def main(out):
    agg=read(out/'aggregate.json');prefix=read(out/'prefix.json');used=read(out/'receipt.json')
    files=sorted((out/'four').glob('*.json')); all_four=[read(x) for x in files]
    arms=['S8','C8','LS','base8']; n=sum(v['scored'] for v in used.values());m=sum(v['used_by_actuator'] for v in used.values())
    res=['# Сравнение оптики на трёх заранее назначенных маршрутах плавного наведения',
         f'Каждая из четырёх камер создавала свой RGB в физическом контуре Go2. Все {n} снятых кадров вошли в PSNR и проверку угловой калибровки. Привод фактически принял {m}/{n} измеренных RGB. В статическом трекинге использованы пол и неподвижные ограждения. [Основной протокол](REGISTRATION.md) · [Счётчик фактического потребления кадров](receipt.json)',
         '## Командное и сенсорное управление с одной экспозицией GS8 и одним ISP',
         '| Пара и величина, положительное значение лучше для первой камеры | Среднее по стартам | 95% интервал по трём стартам |','|---|---:|---:|']
    for term,label in [('post/epe','Снижение условного EPE, эквивалентные px192'),('post/retention','Удержание на общих резких точках, доля'),('post/all_epe','Снижение EPE со штрафом за потерю геометрии'),('post/all_retention','Удержание от всех исходных точек, доля'),('post/PSNR_full','Полный PSNR, дБ'),('post/PSNR_crop8','PSNR с обрезкой 8 px, дБ')]:
        x=agg['C8']['benefit'][term];ci=x['ci95']
        res.append(f"| C8 против S8. {label} | {fmt(x['mean'])} | "+ ('—' if ci is None else f"[{fmt(ci[0])}, {fmt(ci[1])}]")+' |')
    res+=['Интервал Стьюдента использует по одному результату от каждого известного старта. Одна величина сначала усредняется по неперекрывающимся окнам внутри старта. Изображения и 3D-точки одного исполнения не увеличивают число независимых стартов.',
          '## Одни и те же мировые точки для всех четырёх камер',
          '| Камера | Поддержанные окна / 15 | Начальные кандидаты → геометрически видимые → резко удержанные у всех | Условный EPE, экв. px192 | Удержание | Штрафной EPE от всех точек | Полный / crop8 PSNR, все 72, дБ |','|---|---:|---:|---:|---:|---:|---:|']
    common={};counts={k:sum(z['primary']['counts'][k] for z in all_four) for k in ['initial','geometric','sharp','supported']}
    for arm in arms:
        row={}
        for k in ['epe','retention','all_epe']:
            ar=[z['primary']['arms'][arm]['post'][k]['window_mean'] for z in all_four];ar=[v for v in ar if v is not None];row[k]=float(np.mean(ar)) if ar else None
        for k in ['full','crop8']:
            row[k]=float(np.mean([z['photo'][arm]['post'][k]['all72'] for z in all_four]))
        common[arm]=row
        res.append(f"| {arm} | {counts['supported']}/15 | {counts['initial']} → {counts['geometric']} → {counts['sharp']} | {fmt(row['epe'])} | {fmt(row['retention'])} | {fmt(row['all_epe'])} | {row['full']:.2f} / {row['crop8']:.2f} |")
    res+=['Этот дополнительный пересчёт сохраняет опору лишь при общей физической видимости и успешном резком треке во всех четырёх реально пройденных путях. Выбывающие точки отражены в штрафном EPE. Все камеры используют один ADC/Photon. S8 и C8 различаются доступом регулятора наведения к истории уже выданных собственных команд. LS использует сенсорное управление и переменный затвор 8/20 мс. base8 использует базовый контроллер при GS8. [Дополнительный контроль и время его регистрации](FOUR-CAMERA-CONTROL.md)',
          '## Фактическое расхождение S8 и C8',
          '| Старт | Первый разный моторный вектор, с | Первая разная позиция камеры, с | Длина одинакового RGB-префикса, кадров | Позиции внешней цели |','|---|---:|---:|---:|---:|']
    for key,v in sorted(prefix.items()):
        if not key.endswith('-C8'):continue
        tar=v['target']['measured_xyz'];raw=v['sequence']['raw'];res.append(f"| {key[:-6]} | {fmt(v['motor']['raw_actor']['first_difference_s'])} | {fmt(v['physics']['camera_position_m']['first_difference_s'])} | {raw['prefix_equal_points']} | {tar['all_equal_points']}/{tar['total']} равны |")
    res+=['Полный и обрезанный PSNR сопоставляют каждый нативный кадр со своей истинной резкой центральной позой в общей отражательной шкале. После расхождения Go2 меняются ракурс и содержание кадра. Для причинной интерпретации сохранены материалы на одном и том же первом кадре и штраф против потери ранее наблюдавшихся точек. [Все окна, RAW и POST, потери видимости и PSNR](README.md) · [Проверка мировых поверхностей](surfaces.json) · [Документация нативной серии](../north-star-wide-adc-servo-integration-dev-v1/REGISTRATION.md)']
    (out/'OVERVIEW.md').write_text('\n\n'.join(res).replace('|\n\n|','|\n|')+'\n')
    (out/'common-four.json').write_text(json.dumps(dict(counts=counts,post=common),indent=2)+'\n')

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,default=Path(__file__).resolve().parent);main(p.parse_args().out)
