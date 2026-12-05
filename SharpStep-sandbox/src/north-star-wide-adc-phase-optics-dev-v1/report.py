"""Publish all optical endpoints with independent start as the inferential unit."""
import argparse,json
from pathlib import Path
import numpy as np
from scipy.stats import t
HERE=Path(__file__).resolve().parent
def read(p):return json.loads(p.read_text())
def fmt(v,n=3):return '—' if v is None else f'{v:.{n}f}'
def put(rows,p):p.write_text('\n\n'.join(rows).replace('|\n\n|','|\n|')+'\n')
def stat(vals):
    a=np.array(vals,float);n=len(a);m=float(np.mean(a)) if n else None
    h=float(t.ppf(.975,n-1)*np.std(a,ddof=1)/np.sqrt(n)) if n>1 else None
    return dict(states=n,mean=m,ci95=[m-h,m+h] if h is not None else None)
def val(case,arm,clock,key):
    if key in ('full','crop8'):return case['photo'][arm][clock]['post'][key]['all72']
    return case['primary']['arms'][arm][clock]['post'][key]['window_mean']
def pretty(stat):
    f=stat['ci95'];return fmt(stat['mean'])+(f" [{fmt(f[0])}, {fmt(f[1])}]" if f else '')
def contrast(cases,a,b,ca,cb):
    out={}
    for key in ['epe','retention','all_epe','all_retention','full','crop8']:
        s=-1 if 'epe' in key else 1
        by={}
        for case in cases:
            x,y=val(case,a,ca,key),val(case,b,cb,key)
            if x is None or y is None:continue
            by.setdefault(case['route'],[]).append(s*(x-y))
        out[key]=stat([float(np.mean(u)) for u in by.values() if len(u)==2 or len(cases)==1])
    return out
def details(cases):
    rows=['## Угловой трек и фотометрия', '| Маршрут и материал | Окна с общими опорами / 5 | Исходные точки → общая видимость → общая резкая опора | Камера, шкала | EPE RAW / POST, экв. px192 | Удержание POST | EPE POST со всеми потерями | PSNR RAW full/crop8, 72 кадра | PSNR POST full/crop8, 72 кадра |','|---|---:|---:|---|---:|---:|---:|---:|---:|']
    for d in cases:
        v=d['primary']
        for a in v['arms']:
            for c in ['own','common']:
                data=v['arms'][a][c];p=d['photo'][a][c];pf=lambda mode:'/'.join(fmt(p[mode][k]['all72'],2) for k in ['full','crop8'])
                rows.append(f"| {d['route']} {d['kind']} | {v['supported_windows']}/5 | {v['initial']} → {v['common_geometry']} → {v['common_sharp']} | {a}, {c} | {fmt(data['raw']['epe']['window_mean'])} / {fmt(data['post']['epe']['window_mean'])} | {fmt(data['post']['retention']['window_mean'])} | {fmt(data['post']['all_epe']['window_mean'])} | {pf('raw')} | {pf('post')} |")
    return rows
def write(out,pilot):
    if pilot:
        p=read(out/'pilot.json');m=p['primary'];x=contrast([p],'S7','S0','common','common');own=contrast([p],'S7','S0','own','own');price=contrast([p],'S7','S7','common','own')
        rows=['# Один нативный парный пилот S0/S7, anticipate-01, red',
              f"Основные 5 окон содержали {m['initial']} заранее определённых неподвижных ориентиров, общая видимость {m['common_geometry']}, общая резкая опора {m['common_sharp']}. Угловой выигрыш S7 против S0 составляет {pretty(x['epe'])} на требуемом времени контроллера и {pretty(own['epe'])} на собственных центрах. Для уже снятой S7 изменение выигрыша при переходе с собственной оценки на общий момент составляет {pretty(price['epe'])} px192 и {pretty(price['full'])} дБ. Один известный старт не даёт независимого доверительного интервала."]
        rows+=details([p]);rows+=['[Метод и отбор опор](REGISTRATION.md) · [Все окна и оба набора времён](pilot.json)']
        put(rows,out/'PILOT.md');return
    grid=read(out/'grid.json');groups={g:[v[g] for v in grid.values()] for g in ['S','C','L','all']}
    result={};rows=['# Что меняется, если снимать на 7,5 мс раньше',
        'Два заранее выбранных состояния Go2, два возможных цвета новой движущейся цели и шесть камер. Положение каждой статической точки взято из предыдущего независимого от этого опыта выбора. Ошибку измеряем в эквивалентных пикселях камеры при ширине 192. Во всех главных сравнениях разные фазы и оба времени оценки имеют один набор 3D-точек. [Регистрация](REGISTRATION.md)',
        '## Одна голова и две фазы',
        '| Сравнение и момент оценки | Снижение EPE, экв. px192 | Прирост удержания, доля | Снижение EPE со штрафом за физические потери | Изменение полного PSNR, дБ | Изменение crop8 PSNR, дБ |',
        '|---|---:|---:|---:|---:|---:|']
    for tag in ['S','C','L']:
        cases=groups[tag]
        for clk in ['own','common']:
            x=contrast(cases,tag+'7',tag+'0',clk,clk);result[tag+'7 vs '+tag+'0/'+clk]=x
            rows.append('| '+tag+'7 против '+tag+'0, '+clk+' | '+' | '.join(pretty(x[k]) for k in ['epe','retention','all_epe','full','crop8'])+' |')
        x=contrast(cases,tag+'7',tag+'7','common','own');result[tag+'7/common vs own']=x
        rows.append('| '+tag+'7, оценка common против own | '+' | '.join(pretty(x[k]) for k in ['epe','retention','all_epe','full','crop8'])+' |')
    rows+=['В строках common наблюдаемые начальные координаты LK совпадают с требуемыми координатами на сетке контроллера. Положительное снижение ошибки означает меньший EPE у первого указанного варианта. Потеря видимости, перекрытие или отсутствие резкого трека получают 2 px192 в полном исходном знаменателе. Значения внутри старта усредняются по двум материалам; 95% t-интервал по двум физическим стартам (df=1) носит описательный характер.',
           '## Одинаковая геометрия для командной и сенсорных камер на требуемом времени',
           '| Пара на общем времени | Снижение EPE | Прирост удержания | Полный PSNR | crop8 PSNR |','|---|---:|---:|---:|---:|']
    for a,b in [('S7','S0'),('C7','S0'),('C7','C0'),('C7','L0'),('C7','S7'),('C7','L7')]:
        x=contrast(groups['all'],a,b,'common','common');result[a+' vs '+b+'/common-all']=x
        rows.append('| '+a+' против '+b+' | '+' | '.join(pretty(x[k]) for k in ['epe','retention','full','crop8'])+' |')
    cs=[x['primary'] for x in groups['all']];sums={k:sum(v[k] for v in cs) for k in ['supported_windows','initial','common_geometry','common_sharp']}
    rows+=[f"В строгой шестисторонней контрольной таблице поддержаны {sums['supported_windows']}/20 основных окон. {sums['initial']} первоначальных ориентиров дали {sums['common_geometry']} физически видимых общих треков и {sums['common_sharp']} общих резких треков. Поверхность движущейся цели исключена из EPE; она сохраняется полностью в обоих эталонах PSNR."]
    rows+=details(groups['all'])
    rows+=['После расходящихся действий привод меняет фактическую траекторию Go2. Каждый эталон строится на своей физической траектории; обеим ветвям предъявляется одно и то же мировое положение неподвижной точки. Камера с меньшей ошибкой на собственном центре может получить больший штраф на требуемой временной сетке. [Каждое окно и потеря](grid.json) · [Точные входы и два покадровых эталона](records) · [Основной опыт привода](../north-star-wide-adc-phase-live-dev-v1/REGISTRATION.md)']
    put(rows,out/'README.md');(out/'results.json').write_text(json.dumps(dict(contrasts=result,six_camera_coverage=sums),indent=2,allow_nan=False)+'\n')
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--pilot',action='store_true');p.add_argument('--out',type=Path,default=HERE);a=p.parse_args();write(a.out,a.pilot)
