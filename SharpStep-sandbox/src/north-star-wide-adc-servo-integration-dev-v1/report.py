"""Join full native audits and the separately implemented matched static-landmark score."""
import json,sys,hashlib
from pathlib import Path
import numpy as np
R=Path(__file__).resolve().parent
D=json.loads((R/'design.json').read_text())
read=lambda p:json.loads(p.read_text())
def p95(x):
    return float(np.quantile(x,.95,method='higher'))
def frac(x):return round(100*x,2)
def write_json(path,data):path.write_text(json.dumps(data,indent=2,allow_nan=False,default=lambda x:x.item())+'\n')
def main():
    paths={};summ={};stage={};pairs=[];target={}
    for spec in D['clips']:
        r=spec['clip_id'];target[r]=read(R/(r+'-target-tracks.json'))
        for a in D['arms']:
            key=r+'-'+a;path=R/'cases'/key;row=read(R/'cases-scores'/(key+'.json'));paths[key]=row
            ev=read(path/'events.json');f=ev['frames'][:60];act=ev['acts'];selection={e['selected']:e for e in act if e['selected'] is not None}
            with np.load(path/'wall-clock.npz') as z:t=z['time_s'];h=z['host_s'];ep=z['epoch']
            close=np.array([np.interp(x['center_s']+x['exposure_ms']/2000,t,h) for x in f])
            ready=np.array([x['ready_host'] for x in f]);metric=lambda arr:dict(p50_ms=1000*np.median(arr),p95_ms=1000*p95(arr))
            met=[('close_to_radiance',np.array([x['rendered_host'] for x in f])-close),
                 ('adc_shot',np.array([x['noise']['adc_ready_s']-x['noise']['wall_shot_started'] for x in f])),
                 ('tone_uint16_to_rgb8',np.array([x['noise']['tone_ready_s']-x['noise']['adc_ready_s'] for x in f])),
                 ('raw_noise_measure',np.array([x['observe_host']-x['post_started'] for x in f])),
                 ('photon',np.array([x['filter_host']-x['observe_host'] for x in f])),
                 ('publish_to_poll',np.array([selection[i]['poll_host']-ready[i] for i in range(60) if i in selection])),
                 ('poll_to_write',np.array([e['applied_host']-e['poll_host'] for i,e in selection.items() if i<60])),
                 ('full_close_to_publication',ready-close)]
            postfloor=[];real=[]
            for i,x in enumerate(f):
                earliest_tick=x['closed_native_s'];complete=np.interp(earliest_tick,t,h)
                next_a=next(e for e in act if e['poll_host']>=complete)
                postfloor.append(1000*(next_a['applied_host']-ep-x['center_s']))
                if i in selection:real.append(1000*(selection[i]['applied_host']-ep-x['center_s']))
            stage[key]=dict(components={n:metric(v) for n,v in met},fixed_clock_zero_compute_floor=p95(postfloor),actual_common_p95=p95(real),effective_shutters={str(ms):sum(z['exposure_ms']==ms for z in ev['frames']) for ms in (8,20)})
        for a in ('C8','base8','LS'):
            pa=read(R.parent/'north-star-wide-adc-servo-optics-v1/pairs'/f'{r}-S8-{a}.json')
            arms=pa['primary']['arms'];tally=pa['primary']['counts']
            dig=lambda key,mode:float(arms[key]['post'][mode]['window_mean'])
            pref=R/'cases'/f'{r}-S8';other=R/'cases'/f'{r}-{a}'
            with np.load(pref/'actors.npz') as x,np.load(other/'actors.npz') as y:
                delta=np.flatnonzero(np.any(x['body_request']!=y['body_request'],axis=1));k=int(delta[0]) if len(delta) else 124
                np.testing.assert_array_equal(x['raw_actor'][:k],y['raw_actor'][:k])
            with np.load(pref/'physics/trajectory.npz') as x,np.load(other/'physics/trajectory.npz') as y:
                eq=np.all(x['camera_position_m']==y['camera_position_m'],axis=(0,2))&np.all(x['camera_orientation_wxyz']==y['camera_orientation_wxyz'],axis=(0,2))
                idx=np.flatnonzero(~eq);first_state=float(x['time_s'][idx[0]]) if len(idx) else None
                assert first_state is None or first_state>=k/50-1e-9
            with np.load(pref/'physical-target.npz') as x,np.load(other/'physical-target.npz') as y:
                np.testing.assert_array_equal(x['measured_xyz'],y['measured_xyz'])
            aa=paths[r+'-'+a];ss=paths[r+'-S8']
            pairs.append(dict(rid=r,other=a,n=tally['sharp'],windows=tally['supported'],conditional_epe=[dig('S8','epe'),dig(a,'epe')],retention=[dig('S8','retention'),dig(a,'retention')],
                        all_epe=[dig('S8','all_epe'),dig(a,'all_epe')],observed_gain_ms=ss['observed_p95']-aa['observed_p95'],common_gain_ms=ss['common_p95']-aa['common_p95'],
                        first_body_command_s=k/50 if k<124 else None,first_physical_pose_s=first_state))
    for a in D['arms']:
        arr=[v for v in paths.values() if v['arm']==a];primary=[q for r in arr for q in r['frames'][:60]]
        practical=np.array([q['observed_ms'] if q['observed_ms'] is not None else np.inf for q in primary])
        common=np.array([q['common_ms'] if q['common_ms'] is not None else np.inf for q in primary])
        summ[a]=dict(primary=len(primary),all_receipts=sum(r['receipts'] for r in arr),qualified=sum(r['qualified'] for r in arr),
            observed_p95=p95(practical),common_p95=p95(common),on_time=int((practical<=1000/30).sum()),correct=sum(r['primary_correct'] for r in arr),
            visible=sum(r['primary_visible'] for r in arr),full=np.mean([q['full'] for q in primary]),crop=np.mean([q['crop'] for q in primary]),
            min_fps=min(r['fps'] for r in arr),max_p95_debt=max(r['p95_debt'] for r in arr),max_end_debt=max(r['end_debt'] for r in arr))
    target_summary=[]
    for r,items in target.items():
        for a in ('C8','base8','LS'):
            rows=[v for v in items if v['first']<60 and v['arm']==a]
            useful=[v for v in rows if v['common_sharp']]
            val=lambda name,k:np.mean([v['arms'][name]['scores']['post'][k] for v in useful]) if useful else None
            target_summary.append(dict(route=r,competitor=a,candidates=sum(v['candidates'] for v in rows),jointly_visible=sum(v['common_visible'] for v in rows),common_sharp=sum(v['common_sharp'] for v in rows),windows=len(useful),epe=[val('S8','epe'),val(a,'epe')]))
    write_json(R/'results.json',dict(quantile='numpy p95 higher',arms=summ,paired=pairs,moving_target=target_summary,stages=stage))
    lines=['# Одна широкоугольная камера и настоящий моторный цикл Go2','',
           'Двенадцать физических симуляций на трёх ранее открытых стартах. Камера 384×216 с полем зрения 82,02° публикует полноразмерный кадр после оцифровки измеренных фотоэлектронов, тонального преобразования и Photon. Инерциальные данные, суставы и контакты в раннем S поступают с замороженными задержками. В C добавляются уже выданные скорость поворота и 12 суставных целей. В обоих случаях риск оценивает своя ранее обученная голова. У всех одинаковые время центра кадра и оптика. [Регистрация](REGISTRATION.md)','',
           '| Контур | Квитанции из 216 | Точный маркер из 180 | ≤33,33 мс из 180 | Плановый / наблюдаемый p95, мс | PSNR full / crop8, дБ | Квалифицированные потоки |','|---|---:|---:|---:|---:|---:|---:|']
    for a,z in summ.items():lines.append(f"| {a} | {z['all_receipts']} | {z['correct']} | {z['on_time']} | {z['common_p95']:.3f} / {z['observed_p95']:.3f} | {z['full']:.3f} / {z['crop']:.3f} | {z['qualified']}/3 |")
    lines+=['','Основная выборка — первые 60 кадров каждого старта, хвост из 12 оценивается отдельно. Квитанции включают хвост. У каждого метода независимая физическая траектория. Точность маркера требует площади истинной цели ≥25 px, нового реально применённого RGB и ошибки прицела ≤16 широких px. В таблице срок 33,33 мс отсчитывается от наблюдаемого физического центра до исполнения реальной команды. Широкая геометрия и этот срок характеризуют инструмент и время симулятора. Последний безопасный срок управления на этих новых траекториях отдельно не калибровали.','',
            '| Старт | Соперник S8 | Общие статические опоры / окна | EPE S8 / соперник | Удержание S8 / соперник | Выигрыш соперника, наблюдаемый p95, мс | Первая различная команда, с |',
            '|---|---|---:|---:|---:|---:|---:|']
    for x in pairs:
        e=x['conditional_epe'];rr=x['retention'];k=x['first_body_command_s']
        lines.append(f"| {x['rid']} | {x['other']} | {x['n']} / {x['windows']} | {e[0]:.4f} / {e[1]:.4f} | {100*rr[0]:.1f}% / {100*rr[1]:.1f}% | {x['observed_gain_ms']:+.3f} | {k if k is not None else 'все равны'} |")
    cp=[x for x in pairs if x['other']=='C8'];cert=sum(x['observed_gain_ms']>=5 and x['common_gain_ms']>=5 and x['conditional_epe'][0]-x['conditional_epe'][1]>=.020 for x in cp)
    lines+=['',f"На {cert}/3 стартов C8 одновременно получил 5 мс по обеим шкалам и 0,020 эквивалентного пикселя над S8. Это исследовательский интеграционный набор. Поддержка и удержание на общих неподвижных точках оценены одинаковыми 12-кадровыми окнами. Внешний кубоид во всех четырёх ветвях каждого старта прошёл побайтно один путь; камеры робота могут расходиться после первого различного моторного такта. [Независимый трекинг](../north-star-wide-adc-servo-optics-v1/REGISTRATION.md)",'','## Точки на самой движущейся цели','',
        'Отдельный LK запускается по резким углам, попавшим на ID 3. На каждом кадре одни и те же трёхмерные точки двигаются с измеренным телом. Опора исключается после потери видимости, смены ID, нарушения согласия глубины или неудачного трека на одном из двух резких эталонов. Основной детектор маркера использует цвет и связные компоненты. [Метод расчёта](target_tracks.py)','','| Старт | Соперник | Кандидаты → видимы → резко удержаны | Окна из 5 | EPE S8 / соперник |','|---|---|---:|---:|---:|']
    for x in target_summary:
        e=x['epe'];fmt='—' if e[0] is None else f'{e[0]:.3f} / {e[1]:.3f}'
        lines.append(f"| {x['route']} | {x['competitor']} | {x['candidates']} → {x['jointly_visible']} → {x['common_sharp']} | {x['windows']} | {fmt} |")
    lines+=['','## Проверки и границы','',
        'Независимый трассировщик перечитал все 24 физические позы робота и цели каждого кадра, включая изменение освещённости внутри выдержки. Простая целочисленная модель воспроизвела каждый ADC14, оба варианта RGB и собственный RGB, которым реально воспользовался привод. До запуска физики была исправлена ссылка на каталог динамической библиотеки. След прерванного импорта сохранён в startup-import-diagnostic. Пара прошла технический допуск до следующих десяти назначений. [Квалификация](cases-pilot.json)',
        '', 'Регулятор цвета получает полный RGB, а моторный датчик подтверждает применение числами сустава, скоростью корпуса и реальным монотонным временем. Общее PRE и POST включает измерение шума для всех голов. В адаптивном LS выдержка зависит от i−2 только при наличии собственной моторной квитанции до программирования. Истинные свет, область объекта и координаты используются для построения физического мира и проверки. Симулированный АЦП и локальная обработка не включают аппаратную пересылку ADC14. Сравнение S и C относится к интегрированному раннему регулятору и учитывает различие весов обученных голов. [Воспроизведение](reproduce.sh)',
        '', 'Компоненты измерены на одной трассе для каждого кадра. В results.json есть p50/p95 от закрытия до готового интеграла, конверсия электронов, tone, измерение шума, Photon, ожидание контроллера и вызов до применения. Полная задержка измерена непосредственно и включает все указанные участки. Теоретический предел там же условно обнуляет вычисления после последнего физического состояния и сохраняет исходные реальные такты. [Результаты](results.json)']
    lines+=['','## Где теряется время','','| GS8, путь и регулятор | Закрытие → интеграл | Фотоны → ADC | tone | оценка шума | Photon | Публикация → опрос | Опрос → сустав | Реальный p95 / условный предел |','|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    for k,z in stage.items():
        if k.endswith('S8') or k.endswith('C8'):
            m=z['components'];keys=['close_to_radiance','adc_shot','tone_uint16_to_rgb8','raw_noise_measure','photon','publish_to_poll','poll_to_write']
            lines.append('| '+k+' | '+' | '.join(f"{m[j]['p95_ms']:.2f}" for j in keys)+f" | {z['actual_common_p95']:.2f} / {z['fixed_clock_zero_compute_floor']:.2f} |")
    lines+=['','Все величины — миллисекунды и эмпирический p95 с правилом higher. Колонка условного предела разрешает готовый RGB сразу при последнем требуемом такте физики и сохраняет записанные интервалы контроллера и фактического применения. Опрос может ждать почти полные 20 мс после публикации. Непосредственно измеренный p95 от центра до привода учитывает эту сетку. Испытаний другого сдвига центра в этом пакете нет.']
    lines+=['','Независимый четырёхсторонний расчёт использует одну и ту же совокупность 548 резких ближних опор для всех участников. На этих опорах LS даёт EPE 0,235, S8 0,337, C8 0,319. В главном парном сравнении S8/C8 остаются 604 опоры; изменение EPE мало и меняет знак между маршрутами. [Четырёхсторонняя сверка](../north-star-wide-adc-servo-optics-v1/OVERVIEW.md)',
            '', 'Раздельный прогноз по записанным очередям сохраняет стоимость обработки растра, моделирует перенос оптических поз по сетке 200 Гц и сохраняет настоящие моменты вызова и записи мотора. Из двух заранее обозначенных фаз 0 и −7,5 мс ранняя даёт прогноз общего p95 19,2–25,8 мс на S8/C8. Для собственного центра прогноз 26,6–33,3 мс, и для части кадров запас к первому вычисленному такту всего 0,025–0,278 мс. Это условный прогноз; измерение с иной фазой и новыми внешними событиями оформляется отдельно. [Расчёт](phase-budget.json)']
    (R/'README.md').write_text('\n'.join(lines)+'\n')
if __name__=='__main__':main()
