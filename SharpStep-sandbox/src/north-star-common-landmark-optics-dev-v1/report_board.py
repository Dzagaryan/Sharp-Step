"""Summarize exactly the frozen nine paths with routes nested within three families."""
from pathlib import Path
import json
import statistics
H=Path(__file__).resolve().parent
def read(p):return json.loads(p.read_text())
def write(p,d):p.write_text(json.dumps(d,indent=1,sort_keys=True,allow_nan=False)+'\n')
R=read(H/'results.json')
BASE=H.parent/'north-star-fast-turn-preview-optics-dev-v1'
old=read(BASE/'results.json')['groups']['primary']; shared=read(BASE/'sibling-points/results.json')
placements=read(H/'placements.json');clearance=read(H/'clearance.json')
methods=['raw2','photon2','raw8','photon8','raw10','photon10','raw20','photon20','S','P','sharp']
def nums(x,nd=3):return '∞' if x is None else f'{x:.{nd}f}'.replace('.',',')
def test(rows,arm,base):
    a,b=rows[arm],rows[base]
    gains=dict(epe=b['epe']-a['epe'],retention=a['retention']-b['retention'],full=a['full']-b['full'],crop8=a['crop8']-b['crop8'])
    return dict(gains=gains,pass_joint=gains['epe']>=.02 and gains['retention']>=-.03 and gains['full']>=-.10 and gains['crop8']>=-.10)
checks={}
routes=[]; families=[]
for f,data in R['families'].items():
    cl=placements[f]['chosen'];rays=[x['rays']['center'] for x in data['routes'].values()]
    families.append([f,shared[f]['eligible_all_three'],f"{cl['all36_visible']}/117",data['detected'],data['visible_in_all'],f"{data['common_count']} / {data['board_count']}",nums(100*sum(x['hit'] for x in rays)/sum(x['total'] for x in rays),2)])
    for name,rr in data['routes'].items():
        groups=rr['groups']; delta=groups['common']['S']['epe']-groups['common']['P']['epe']
        routes.append([rr['clip'],rr['ordinary_eligible'],data['common_count'],nums(rr['rays']['center']['fraction']*100,2),*[
            nums(groups['common'][a]['epe'],4) for a in ('photon8','S','P')],nums(delta,4),f"{nums(rr['photo']['P']['full'],2)} / {nums(rr['photo']['P']['crop8'],2)}"])
for g in ('own','common','board'):
    checks[g]={}
    for arm,ref in [('P','S'),('P','photon8'),('S','photon8'),('photon8','raw8')]:
        by={}
        for f,v in R['families'].items():
            for n,r in v['routes'].items():
                by[r['clip']]=test({k:{**r['photo'][k],**v2} for k,v2 in r['groups'][g].items()},arm,ref)
        checks[g][arm+'_vs_'+ref]=dict(macro=test(R['metrics'][g],arm,ref),by_route=by,passing=sum(v['pass_joint'] for v in by.values()),total=len(by))
write(H/'contrasts.json',checks)
def table(names,rows):
    return '\n'.join(['| '+' | '.join(names)+' |','| '+' | '.join(['---']*len(names))+' |',*['| '+' | '.join(map(str,row))+' |' for row in rows]])
summary=[]
for k in methods:
    mm=R['metrics']
    summary.append([k,nums(mm['own'][k]['epe'],4),nums(mm['common'][k]['epe'],4),nums(mm['board'][k]['epe'],4),
                  nums(100*mm['own'][k]['retention'],2),nums(100*mm['common'][k]['retention'],2),nums(mm['common'][k]['full'],2),nums(mm['common'][k]['crop8'],2)])
agg=R['metrics']['common']
all_r=[x for f in R['families'].values() for x in f['routes'].values()]
def rw(ms):
    cs=[r['rays']['center'] if ms==0 else r['rays']['shutters'][str(ms)] for r in all_r]
    return ('центр' if ms==0 else str(ms)+' мс',sum(x['hit'] for x in cs),sum(x['total'] for x in cs),nums(100*sum(x['hit'] for x in cs)/sum(x['total'] for x in cs),3))
out=f"""# Общие ориентиры в трёх вариантах быстрого поворота Go2

На исходном естественном фоне все три траектории одного манёвра прослеживали соответственно **0, 0 и 4** общих ориентира. Один неподвижный текстурированный щит на семейство дал **19, 16 и 46** общих 3D-точек. Теперь наблюдаемы все девять заранее назначенных комбинаций. На этих точках сенсоры S дали EPE **{nums(agg['S']['epe'],4)}**, сенсоры с заранее полученной командой P — **{nums(agg['P']['epe'],4)}**, а фиксированные GS8+Photon — **{nums(agg['photon8']['epe'],4)} px192**. К S у P полный/crop8 PSNR вырос на **{nums(agg['P']['full']-agg['S']['full'],3)} / {nums(agg['P']['crop8']-agg['S']['crop8'],3)} дБ**, обе политики удержали 243/243 маршрутных трека. Ни в одном из девяти назначений P не выиграла у S требуемые 0,020 px192 на общих ориентирах.

## Геометрическая проверка

Во всех вариантах камера Mini 384×216, объектив 276 пикселей, 30 кадров/с, центр и траектория из записи PhysX. Одно окно длиной 12 кадров, исходные индексы 48–59. На каждую из выдержек GS2/8/10/20 приходится 48 временных середин интервалов с равными весами. Поверхность добавлена в мировых координатах. Каждый луч сначала встречает ближайшую из исходных поверхностей или щит. Размер 24×16 см, текстура и начальное зерно шума одинаковы по правилам первичной калибровки. Все 432 экспозиции имеют отдельный журнал 48 попаданий и контрольных сумм линейного интеграла, RAW и Photon. Внешняя трасса управления позволяет восстановить принятый пакет и причинно допустимый выбор S/P в каждом кадре. Новые RGB получены на записанных траекториях. Показатели времени доставки и исходы моторных коррекций этим изображениям не присваиваются. [Регистрация](REGISTRATION.md) · [Позиции и все проверенные кандидаты](placements.json)

{table(['Семейство','Общие на исходном фоне','Видимые контрольные пробы из 117','Начальные углы','Видимы по Z и ID на всех 36 центрах','Общие калиброванные / на щите','Доля первых попаданий в щит, %'],families)}

Исходные центры семейств 01/03 прошли полную калибровку. В семействе 02 старый центр давал 54 из 117 непрерывно видимых проб. После проверки 27 зарегистрированных смещений геометрический максимум составил 81 из 117, ниже цели 80%. Использовано заранее оговорённое запасное правило. Во всех трёх семействах у конкретных углов на щите проверены ID и глубина видимой поверхности. Края, фактически закрытые исходным миром, сохраняются закрытыми. В 108 центральных изображениях независимый расчёт гомографией воспроизвёл каждый пиксель ID7. [Независимые маски и глубина](independent/geometry.json)

На полном проезде из 1001 такта в каждой ветви минимальный разрыв с расширенным габаритным параллелепипедом робота составил {nums(min(x['min_enlarged_box_separating_gap_m'] for x in clearance.values()),3)} м. Оболочка включает фактически записанную область центров стоп и 20 мм запаса у стоп. Минимальное измеренное расстояние до сфер стоп радиусом 20 мм — {nums(min(x['min_foot_surface_for_20mm_radius_m'] for x in clearance.values()),3)} м. Исходный пол, стены и три объекта геометрически отделены от контрольной пластины. Оценка относится к виртуальному размещению поверхности. Крепёж, физический монтаж и динамические коллизии отдельного тела в PhysX в этом опыте не моделировались. [Зазоры по всем девяти траекториям](clearance.json)

![Три одинаково выбранных кадра 53 с реальной маской щита и проекциями общих опор](common-landmarks.png)

## Оптика и знаменатели

У обычного протокола 344 квалифицированных точки с учётом повторного наблюдения в разных ветвях. На строгом общем наборе 81 уникальная мировая точка и 243 наблюдения маршрута. Из них 78 точек на щите и 3 на исходных поверхностях. Во всех трёх случаях квалификация требует пройти штатный двусторонний LK на резком видеоряде по всем 12 центрам. Для общего набора дополнительно нужны один ID объекта и согласованная оптическая глубина во всех 36 кадрах. EPE дана в пикселях, приведённых к ширине 192, с верхним пределом ошибки и штрафом за потерю 2. Удержание учитывает весь 12-кадровый путь. В каждой строке среднее по ветвям, затем по трём семьям. Полный и crop8 PSNR в дБ усредняются по всем 108 кадрам; для sharp ошибка в сравнении с собственным эталоном равна нулю. [Точки, ветви и исходные числа](results.json)

{table(['Режим','EPE обычная','EPE общая','EPE на щите','Удержание обычное, %','Удержание общее, %','Полный PSNR','Crop8 PSNR'],summary)}

{table(['Траектория','Обычных опор','Общих опор','Пиксели щита, %','EPE GS8+Photon','EPE S','EPE P','Выигрыш EPE P к S','PSNR P full / crop8'],routes)}

S и P выбрали разную выдержку в {sum(sum(x!=y for x,y in zip(a['exposure_S'],a['exposure_P'])) for a in all_r)} из 108 кадров. На обычном наборе средняя EPE P улучшилась к S на {nums(R['metrics']['own']['S']['epe']-R['metrics']['own']['P']['epe'],4)} px192, на общем ухудшилась на {nums(agg['P']['epe']-agg['S']['epe'],4)}, на точках щита ухудшилась на {nums(R['metrics']['board']['P']['epe']-R['metrics']['board']['S']['epe'],4)}. Обычный и строгий наборы отвечают на разные вопросы о покрытии. На контрольном объекте у всех 11 методов удержание 100%, при этом различия EPE сохраняются. Sharp оценивается тем же LK, у которого возможна субпиксельная ошибка на идеальном видео. Резкий эталон задаёт геометрию и фотометрию, а его измеренная LK EPE не обязана быть ниже всех. Проектный совместный порог P к S (≥0,020 px192, ≥−3 п.п. удержания, ≥−0,10 дБ full и crop) прошли {checks['own']['P_vs_S']['passing']}/9 на обычном, {checks['common']['P_vs_S']['passing']}/9 на общем и {checks['board']['P_vs_S']['passing']}/9 на щите. Эти три старта служат калибровкой измерения, для вывода о популяции требуется независимая выборка. [Парные исходы и допуски](contrasts.json)

Исходный естественный контроль поддерживал 6/9 обычных назначений и 39 маршрутных треков. Тогда EPE GS8+Photon, S и P составляла {nums(old['stats']['photon8']['epe'],4)}, {nums(old['stats']['S']['epe'],4)} и {nums(old['stats']['P']['epe'],4)}. В этом зафиксированном сравнении средняя ошибка P была выше S на {nums(old['stats']['P']['epe']-old['stats']['S']['epe'],4)}. Искусственный щит дал возможность проверить влияние команд и при одинаковом содержании области измерения во всех трёх манёврах. [Первичный опыт](../north-star-fast-turn-preview-optics-dev-v1/README.md) · [Естественные общие 3D-точки](../north-star-fast-turn-preview-optics-dev-v1/sibling-points/README.md)

## Реально видимая часть кадра и воспроизведение

{table(['Оптический момент','Первые попадания в щит','Все лучи','Доля, %'],[rw(i) for i in (0,2,8,10,20)])}

Независимая реализация на NumPy проверена в каждом из 108 центров. Для исходного кадра 48 на всех 9 путях и всех 4 выдержках проверены все 48 подэкспозиций, оптический интеграл, итоговый шум и оригинальная реализация Photon. Центральные пиксели вне щита побайтово совпали с исходным sharp. При повторном построении в отдельной папке совпали все массивы, журналы экспозиций и полный итог скоринга. Перед скорингом S/P восстановлены по причинно доставленным данным IMU, суставов, контактов и фактической шины контроллера. Исходные и повторные фотографии доступны в `images` и `repeat/images`. [Команда воспроизведения](reproduce.sh) · [Файлы изображений и журналов](images.sha256)
"""
(H/'README.md').write_text(out)
