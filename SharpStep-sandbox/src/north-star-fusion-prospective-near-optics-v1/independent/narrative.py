from pathlib import Path
import json
import statistics
H=Path(__file__).resolve().parent;ROOT=H.parent
def rd(p):return json.loads(p.read_text())
d=rd(H/'aggregation.json');s=rd(H/'seeds.json');cases=[rd(H/f'physical-{q}.json') for q in ['01','12']]
path=[p for c in cases for w in c['windows'] for p in w['paths'].values()]
files=[rd(p) for p in (ROOT/'scores').glob('*.json') if 'repeat' not in p.name]
empty=[(row['route'],w['first']) for row in files for w in row['windows'][:5] if not any(w['common'])]
incomplete={a:sum(not w['paths'][a]['all_receipts'] for c in files for w in c['windows'][:5]) for a in ['ready-lk','ready-affine','ready-fusion']}
elig={a:sum(sum(w['paths'][a]['eligible']) for c in files for w in c['windows'][:5]) for a in incomplete}
def dec(v,n=4):return f'{v:.{n}f}'.replace('.',',')
summary=dict(primary_independent_routes=12,technical_repeats=1,source_frames_checked=sum(sum(x['received'].values()) for x in cases),
             physical_projected_rays=sum(p['rays'] for p in path),endpoint_comparisons=sum(p['endpoint_items'] for p in path),
             max_endpoint_error=max(p['max_endpoint_error'] for p in path),max_axial_depth_delta_m=max(p['max_ray_depth_error_m'] for p in path),
             max_psnr_delta_db=max(c['max_rgb_psnr_error_db'] for c in cases),numeric_statistics_checked=d['compared_numeric_values'],
             max_statistics_delta=d['max_abs_diff'],empty_common=empty,missing_delivery_windows=incomplete,arm_qualified=elig,
             coverage=d['groups']['first60']['width192']['common']['coverage'],epe_gains={})
for scale in ('width192','calibrated'):
    summary['epe_gains'][scale]={}
    for scope in ['common','all_assigned']:
        c=d['groups']['first60'][scale][scope]['comparisons'];summary['epe_gains'][scale][scope]={}
        for name in ['native_lk','native_affine']:
            x=c['native_fusion vs '+name]
            summary['epe_gains'][scale][scope][name]={k:{f:v[f] for f in ['n','mean','ci']} for k,v in x['gain'].items()}
            summary['epe_gains'][scale][scope][name]['passes']=x['passes_all_four_lower_bounds']
(H/'summary.json').write_text(json.dumps(summary,sort_keys=True,indent=1,allow_nan=False)+'\n')
ss=['# Независимая проверка оптики на двенадцати новых маршрутах Go2','',
'**На общей видимой опоре нижняя доверительная граница выигрыша fusion не достигла +0,020 px ни против LK, ни против аффинного трекера.** Интервалы содержат как практически значимое улучшение, так и практически значимое ухудшение; эквивалентность в пределах ±0,020 также не установлена. Все двенадцать стартов представлены. Сводка учитывает техническое повторение первого только отдельно.','',
'| Шкала EPE | Какие точки входят | Fusion относительно LK, среднее [95%] | Fusion относительно affine, среднее [95%] |','|---|---|---:|---:|']
for scale in ['width192','calibrated']:
    for scope,lab in [('common','Общие квалифицированные'),('all_assigned','Все назначенные')]:
        row=summary['epe_gains'][scale][scope]
        def f(k):
            v=row[k]['epe'];return f'{dec(v["mean"])} [{dec(v["ci"][0])}; {dec(v["ci"][1])}]'
        ss.append(f"| {scale} | {lab} | {f('native_lk')} | {f('native_affine')} |")
ss+=['','Положительный выигрыш означает меньшую ошибку fusion. В шкале width192 расстояния равны 0,5 от пикселя исходного изображения, в шкале calibrated — 0,625. Отсечение 2 применяется **после** масштабирования. Промах получает 2, непрерывное удержание требует ошибки ≤0,75 на всех 11 переходах. Поэтому перевод окончательных результатов простым множителем некорректен. На common удержание в буквальной шкале изменилось к LK на −3,254 п.п. [−10,61; +4,10], к affine на −1,135 п.п. [−8,65; +6,38]. Разница полного/crop8 PSNR к LK составляла −0,0150/−0,0151 дБ, к affine −0,00010/+0,00004. Обе фотометрические нижние границы против каждого соперника выше −0,10 дБ.',
'','## Знаменатели и фактические поступления','',
f"В первых 60 кадрах каждого старта назначено 4 863 начальных мировых точки в 60 окнах. В 56/60 окон прошли общие 2 467 точек. Четыре остальных окна сохранены в отчёте по покрытию: {', '.join(a+' f'+str(b) for a,b in sorted(empty))}. Для all_assigned в них продолжают действовать заданные штрафы. У родного пути каждой системы собственная sharp-квалификация покрыла соответственно {elig['ready-lk']}, {elig['ready-affine']}, {elig['ready-fusion']} из 4 863 назначений (LK, affine, fusion). Так общая поддержка и все назначения задают разные вопросы. Для первичных окон с недоставкой хоть одного полного рабочего кадра получено {incomplete['ready-lk']}/{incomplete['ready-affine']}/{incomplete['ready-fusion']} по трём системам.",
'',
f"Расчёт из чисел каждого исходного ориентира восстановил парные маршрутные вклады, 95%-е t-интервалы и условия решения для всех 12 первичных маршрутов, хвоста и отдельного технического повтора, двух шкал, обоих знаменателей и восьми контрастов. Проверено {summary['numeric_statistics_checked']:,} численных элементов. Максимальная разность с исходной сводкой {summary['max_statistics_delta']:.3g}. Нулевые пары остаются в средних, точный знаковый тест использует только ненулевые разности. Кадры и повторения одного маршрута не являются независимыми наблюдениями для интервала.",
'','## Проверка происхождения и причинности','',
f"До открытия исходов выбраны семьи 01 и 12, времена начала окон 0, 24, 48 и все три реальные камеры. Из исходных 200-Гц поз, текущих координат подвижного тела и ограниченных граней восстановлены {summary['physical_projected_rays']:,} лучей. Материалы и маски видимости совпали, максимальное расхождение с растровой оптической глубиной {summary['max_axial_depth_delta_m']:.3g} м. Из резких центров повторно найдены все 495 начальных мировых ориентиров и их резкая квалификация. Для реально полученных изображений, включая независимый сбор повторного sharp, расхождение full/crop8 PSNR до {summary['max_psnr_delta_db']:.3g} дБ. В {summary['endpoint_comparisons']:,} проверенных конечных результатах максимальное численное отклонение {summary['max_endpoint_error']:.3g}.",
'',
'У всех шести полных потоков 432/432 выдачи координаты восстановлены единичным Consumer с фактически развёрнутым ABI и прежним шаблоном отбора, включая потери и восстановление. Байты камеры совпали с реально потреблённым моторным RGB. Готовность RGB предшествует чтению и публикации координаты, публикация предшествует опросу и фактической выдаче 12D. Дополнительный внешний многоточечный тест использует только gray и начальную 2D-точку. Его набор заданий у оценщика содержит фильтр видимости по всей истине окна, поэтому он описывает условную оптическую задачу. На проверенных фрагментах добавление посторонних точек с перестановкой списка не изменило ответ исходным точкам. При замене второй половины изображений результат по уже поступившему префиксу побайтно совпал. Истина нужна для задания и оценки, физический регулятор сам выбирал свой один угол по первому поступившему RGB.',
'',
f"Сравнение с {s['prior_files']} более ранними доступными design.json, содержащими seed записей clips, не нашло пересечений 36 новых значений physics/scene/world с {s['prior_unique_seed_values']} встречавшимися, а также совпадений 12 начальных поз. Этот вывод ограничен доступными структурированными дизайнами. Оптическая приемка здесь относится к восстановленной реальной траектории камер и общим мировым объектам. Влияние командного плана и индивидуальные моторные сроки в этом сравнении не варьировались.",
'','Компактный итог — `summary.json`. Для проверки предусмотрены `reproduce.sh`, оба отдельных физических отчёта, `aggregation.json`, `seeds.json` и подписанные списки файлов.']
(H/'README.md').write_text('\n'.join(ss)+'\n')
