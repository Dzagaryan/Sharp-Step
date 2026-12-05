from pathlib import Path
import json
import numpy as np
R=Path(__file__).resolve().parent;ROOT=R.parent/'north-star-native-full-proprioception-dev-v1'
def main():
    v=[json.loads(p.read_text()) for p in sorted(R.glob('anticipate-*.json'))];assert len(v)==2
    arms=('RQ','RSfull','RSfullQ','RS');cover={k:sum(x['stages']['primary']['coverage'][k] for x in v) for k in ('initial','common_visible','common_sharp','supported','windows')}
    res={}
    for a in arms:
        rows=[x['stages']['primary']['arms'][a] for x in v];photo=[x['photo'][a] for x in v]
        res[a]={k:float(np.mean([z[k]['window_mean'] for z in rows if z[k]['window_mean'] is not None])) for k in ('epe','retention','all_epe','all_retention')}
        res[a].update(full=float(np.mean([z['primary']['full'] for z in photo])),crop=float(np.mean([z['primary']['crop8'] for z in photo])),
                      motor=sum(y['used'] for y in photo),motor_windows=sum(y['complete_motor_windows'] for y in photo))
    (R/'results.json').write_text(json.dumps(dict(all_common=cover,all_arms=res,states=[{k:x[k] for k in ('route','stages','photo','prefix')} for x in v]),indent=2,allow_nan=False)+'\n')
    fmt=lambda z:f'{z:.3f}' if z is not None else '—'
    lines=['# Оптика четырёх регуляторов с разным доступом к состоянию','',
           f"На двух повторно использованных стартах исполнились четыре головы одной и той же GS8 с постоянной фотометрией и одинаковым восстановителем. RSfull задаёт исходные неподвижные 3D-углы. На общих {cover['common_sharp']} реально удержанных ориентирах, в {cover['supported']}/{cover['windows']} 12-кадровых основных окон, наименьший описательный EPE получен у {min(res,key=lambda a:res[a]['epe'])}. Выбор одного максимума или минимума среди восьми небольших физических потоков не задаёт популяционного сравнения. [Регистрация](REGISTRATION.md)",'',
           '| Рабочие входы головы | EPE на пересечении, px192 | Удержание | EPE со штрафом за потерю | PSNR full / crop8, дБ | Квитанции из 144 / полные моторные окна из 10 |','|---|---:|---:|---:|---:|---:|']
    for a,z in res.items():lines.append(f"| {a} | {z['epe']:.4f} | {100*z['retention']:.2f}% | {z['all_epe']:.4f} | {z['full']:.3f} / {z['crop']:.3f} | {z['motor']} / {z['motor_windows']} |")
    lines+=['','Основные 60 кадров по каждому старту, хвост 12 сохранён отдельно; оптика и моторная доставка различаются при вытеснении. Полный/crop8 PSNR вычислены относительно резкого центра собственной физической траектории. Все участники имеют одни и те же мировые неподвижные ориентиры; выход из области видимости или потеря эталонного трека ухудшает отдельный расширенный показатель. Измерено изображение, которое фактически увидит регулятор, а не качество предсказания самого рулевого скалярного выхода.','',
        '| Старт | Пара | Общих подряд полноразмерных кадров из 72 | Первый различный такт команды | Первая различная поза, с |','|---|---|---:|---:|---:|']
    for x in v:
        for z in x['prefix']:
            lines.append(f"| {x['route']} | {z['a']} / {z['b']} | {z['n']} | {z['body_tick'] if z['body_tick'] is not None else 'нет'} | {fmt(z['pose_first_s'])} |")
    lines+=['','До первого разного физического входа у каждого общего кадра проверены источники механической позы и цели, одинаковый свет и затвор и побайтное совпадение RAW, восстановленного RGB и независимо рассчитанного полноразмерного резкого эталона. После различия пути отдельная поза меняет собственный эталон; качество его сравнивается по фиксированным 3D-опорам и собственному PSNR. [Данные по стартам и выигрышам](results.json) · [Исходный моторный эксперимент](../north-star-native-full-proprioception-dev-v1/REGISTRATION.md) · [Воспроизведение](reproduce.sh)']
    (R/'README.md').write_text('\n'.join(lines)+'\n')
if __name__=='__main__':main()
