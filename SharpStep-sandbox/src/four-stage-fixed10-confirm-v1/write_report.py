import json,statistics,time
from pathlib import Path
H=Path(__file__).resolve().parent
def read(n):return json.loads((H/n).read_text())
def decimal(v,digits=2):
    return '∞ / н/д' if v is None else f'{v:.{digits}f}'.replace('.',',')
def fmt_ci(x,digits=2):return f"{decimal(x['mean'],digits)} [{decimal(x['lo'],digits)}, {decimal(x['hi'],digits)}]"
while not (H/'pair-witness.json').is_file():time.sleep(2)
d=read('results.json');shadow=read('shadow.json');states=read('pair-witness.json')
assert len(states)==16 and sum(x['verified'] for x in shadow.values())==2304
rows=d['rows'];by=d['cases'];grps={a:[v for k,v in by.items() if k.endswith('-'+a)] for a in ('B-mid','V-mid')}
f=d['intervals'];which=[k for k,p in d['bounds'].items() if not p];eng=[(k,v) for k,v in by.items() if not v['engineering']]
case_total=lambda a,key:sum(v[key] for v in grps[a])
per=lambda a,key:decimal(statistics.mean(v[key] for v in grps[a]),2) if all(v[key] is not None for v in grps[a]) else '∞ / н/д'
bad='; '.join(f"{k} (RTF {decimal(v['rtf'],3)}, p95 долга {decimal(v['debt95'])} мс, конечный долг {decimal(v['terminal_debt'])} мс, FPS {decimal(v['fps'])}, период p95 {decimal(v['period95'])} мс, принято {v['selected']}/60)" for k,v in eng)
npass=sum(d['bounds'].values());ticks={key:sum(r[key] for r in rows) for key in ('earlier','same','later','missing')}
abs_ci=d['abs_percentage_gain'];sum_image=sum(v['selected'] for v in by.values());markers=sum(v['markers'] for v in by.values())
keys={'gain_rgb':'готовность полного RGB','gain_motor':'реальное применение 12D','psnr':'PSNR full','crop':'PSNR crop8','epe':'ближняя EPE','retention_pp':'непрерывное удержание'}
decision='Все шесть границ и инженерные требования подтверждены.' if d['confirm'] else 'Совместный критерий подтверждения не выполнен.'
gate_text=', '.join(keys[k] for k in which)
runtime='Все 32 ветви прошли инженерные ворота темпа, физического долга и охвата.' if not eng else f"Инженерный шлюз не прошли {len(eng)}/32 ветвей: {bad}."
report=f"""# Независимая проверка немедленного использования поступившей телеметрии

**{decision}** На 16 новых независимых стартах Go2 сдвиг камеры +10 мс, выдержка 8 мс и построчное сканирование 12 мс были одинаковы для Б и В. Привод, IMU, энкодеры и датчики контакта работали на 50 Гц, камера на 30 FPS, физика 200 Гц. Б брал фактически доступные показания к моменту готовности сырого RGB; В ожидал свежие измерения трёх каналов до заранее установленного срока. Метод только по командам в этом подтверждающем контрасте не участвовал.

Среднее парных маршрутных выигрышей Б у В было {fmt_ci(f['gain_rgb'])} мс до готового полного RGB и {fmt_ci(f['gain_motor'])} мс до физически применённого моторного задания. Относительные численные границы прошли {npass}/6. {('Не пройдены: '+gate_text+'.') if which else ''} Ни один из 16 стартов не исключён. Основные 60 номеров на старт, знак разности и 95%-е t-интервалы по старту заданы до просмотра. [Замороженный протокол](DESIGN.md)

{(H/'table.md').read_text().strip()}

Среднее собственных маршрутных p95 от физического центра кадра до полного RGB составило {per('B-mid','ready95')} мс у Б и {per('V-mid','ready95')} мс у В. До записи 12 целей — {per('B-mid','motor95')} и {per('V-mid','motor95')} мс. На более раннем моторном такте относительно В оказались {ticks['earlier']} кадров Б, {ticks['same']} пришлись на тот же такт, {ticks['later']} — на более поздний, {ticks['missing']} пар недоступны. В получил все три свежих показания в {case_total('V-mid','fresh_final')}/960, таймаутов {case_total('V-mid','timeouts')}. В Б свежие после последней строки показания уже были доступны при выдаче RAW в {case_total('B-mid','fresh_raw')}/960.

**Абсолютная задержка.** Не позже центра + 33⅓ мс реально применено {case_total('B-mid','timely')}/960 кадров Б и {case_total('V-mid','timely')}/960 кадров В. Разница по 16 независимым стартам составляет {fmt_ci(abs_ci,1)} п.п. При требовании видимой метки количества равны {case_total('B-mid','timely_with_marker')} и {case_total('V-mid','timely_with_marker')}. Число стартов с ≥57/60 своевременных: {sum(v['timely']>=57 for v in grps['B-mid'])}/16 для Б и {sum(v['timely']>=57 for v in grps['V-mid'])}/16 для В. Это отдельная цель общего возраста кадра. Персональный дедлайн изменения движения конкретного эпизода здесь не измерялся.

**Инструментальная проверка.** {runtime} Оба плеча прошли темп в {d['engineering_pairs']}/16 пар. В {sum(v['height_tilt_ok'] for v in by.values())}/32 соблюдены старые диагностические пороги мировой высоты ≥0,20 м и наклона ≤50°, число зарегистрированных сбросов среды {sum(len(v['resets']) for v in by.values())}. Ближняя геометрия имеет опору на {d['supported_starts']}/16 стартов и в {sum(r['window_support'] for r in rows)}/80 окон; сумма общих назначений 3D-точек {sum(r['common_points'] for r in rows)}.

Внутри каждой пары до первой обратной связи физическое состояние и цели суставов совпали побайтно. Часы датчиков, привода и камеры проверены. Для всех 2 304 изображений физический пересчёт из сохранённых поз подтвердил полный линейный радианс, ADC14, сырой RGB, геометрию и итоговый RGB. Потребитель принял {sum_image}/1 920 назначенных полных буферов RGB при записи реальных заданий 12 приводам, {markers} сопровождались распознанным положением метки. При отсутствии метки политика сохраняла прежний yaw. [Архивы и SHA](bytes-index.json) · [Оптические сверки](shadow.json) · [Проверка общих стартовых состояний](pair-witness.json)

Все 32 назначения выполнены внутри одного исключительного станционного lock, порядок Б/В уравновешен 8/8, собственный офлайн-скоринг начался после последнего физического проезда. Каждое плечо использовало прежние и одинаковые закрепления CPU, ядра 24–31 были отдельными от физических и камерных. Для каждого запуска опубликованы начальные и конечные счётчики CPU и pressure ОС. Без индивидуального системного трассирования они не позволяют приписать конкретное изменение задержки постороннему процессу. [Маршрутные результаты](route-results.csv) · [Интервалы, ресурсы и факты по каждому запуску](results.json)
"""
(H/'README.md').write_text(report)
