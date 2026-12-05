"""Publish pointwise measured response with treatment coverage and safety censoring."""
from pathlib import Path
import hashlib
import json

ROOT=Path(__file__).resolve().parent
D=json.loads((ROOT/'design.json').read_text())
rows={(p['clip'],p['frame']):p for file in (ROOT/'scored').glob('*.json') if (p:=json.loads(file.read_text()))}
if len(rows)!=9:raise ValueError('Exactly nine pointwise cells required')
seeds=D['old_physical_routes']; ag=D['doses_absolute_center_to_motor_ms']
positive={s:next(x['positive_detected'] for x in rows[s,119]['trials'] if x['dose_ms']==-1) for s in seeds}
for (s,i),row in rows.items():
    regular=[t for t in row['trials'] if t['dose_ms']>=0]
    if [t['dose_ms'] for t in regular]!=[0,*ag]:raise ValueError('Missing registered dose')
    monotone=all(a['achieved_ms']<b['achieved_ms'] for a,b in zip(regular,regular[1:]))
    eligible=(row['baseline_qualified'] and positive[s] and monotone and all(t['valid'] and t['probe_yaw_innovation']>0 for t in regular))
    passes=[]
    if eligible:
        for t in regular:
            if not t['regular_pass_within4']:break
            passes.append(t['achieved_ms'])
    row['qualified']=bool(eligible)
    row['tested_passing_bound_ms']=max(passes) if passes else None
    row['right_censored']=len(passes)==len(regular)
    row['first_observed_exceed_ms']=next((t['achieved_ms'] for t in regular if t['valid'] and not t['regular_pass_within4']),None)
    row['effects_nonmonotonic']=any(a['peak_native_image_px'] is not None and b['peak_native_image_px'] is not None and a['peak_native_image_px']>b['peak_native_image_px']+.000001 for a,b in zip(regular,regular[1:]))
points={}
for i in map(int,D['probe_frames']):
    v=[rows[s,i] for s in seeds];eligible=all(r['qualified'] and r['tested_passing_bound_ms'] is not None for r in v)
    points[i]=dict(routes_with_qualified_bounds=sum(r['qualified'] and r['tested_passing_bound_ms'] is not None for r in v),
        conservative_passing_age_ms=min(r['tested_passing_bound_ms'] for r in v) if eligible else None,
        right_censored_on_all_three=all(r['right_censored'] for r in v) if eligible else None)
out=dict(regular_physical_delays=27,zero_controllers=9,positive_controls=3,sensitivity_by_route=positive,pointwise=points,
    assessed_positions_per_old_route='3/900; 897/900 have no associated calibrated age',
    results=[rows[s,i] for s in seeds for i in map(int,D['probe_frames'])])
(ROOT/'results.json').write_text(json.dumps(out,indent=2,allow_nan=False)+'\n')
def f(v,k=2):
    return '—' if v is None else f'{v:.{k}f}'.replace('.',',')
lines=['# Срок применения зрительной команды на длинном маршруте Go2','',
    'Проверены три заранее выбранных кадра на каждом из трёх прежних 30-секундных маршрутов. Симулятор PhysX заново исполнил политику 12 приводов в каждой из 39 ветвей. После развилки зрительный контроллер получил цветные кадры текущей физической траектории. Выдержка была фиксирована на 8 мс. Время доставки кадров воспроизводилось по исходному расписанию. Все возрасты ниже измерены в часах симулятора.','',
    '| Кадр | Центр, с | Поверхность | Фактический возраст при запросе 40/100/200, мс | Максимальное расхождение за 300 мс при этих дозах, нативные пиксели | Приёмка доз ≤4 px |','|---:|---:|---|---:|---:|---|']
by_surface={r['clip_id']:r['surface'] for r in D['clips']}
for i in map(int,D['probe_frames']):
    for s in seeds:
        row=rows[s,i];tr=[q for q in row['trials'] if q['dose_ms']>0]
        lines+=['| '+' | '.join(map(str,(i,f(row['center_s'],3),by_surface[s],' / '.join(f(q['achieved_ms']) for q in tr),
          ' / '.join(f(q['peak_native_image_px'],3) for q in tr),' / '.join('да' if q['regular_pass_within4'] else ('нет' if q['valid'] else 'без оценки') for q in tr))))+' |']
lines+=['','При каждом вмешательстве удерживалась реально выданная предыдущая скорость рыскания, пока возраст выбранного результата не достигал назначенной дозы на сетке актуатора 20 мс. Более свежие результаты в эту паузу тоже ожидали. Затем подавалась именно задержанная команда и возобновлялся выбор свежего доступного RGB. Это определяет, к какому поведению очереди относится чувствительность. Контроль с нулевой добавленной задержкой выполнялся отдельно для каждой пары маршрута и кадра. Оценка сравнивает истинный центр видимой оранжевой цели в 10 кадрах от 0 до 300 мс включительно. В JSON отдельно записан пик на нативной сетке физики 5 мс.','',
    '| Проверка чувствительности на кадре 119 | Изменение координаты при yaw +0,5 рад/с на 200 мс, px | Превышен порог 4 px |','|---|---:|---|']
for s in seeds:
    q=next(t for t in rows[s,119]['trials'] if t['dose_ms']==-1);lines.append(f"| {by_surface[s]} | {f(q['peak_native_image_px'],3)} | {'да' if q['positive_detected'] else 'нет'} |")
lines+=['','| Кадр | Квалифицированные маршруты / 3 | Нижняя проверенная граница возраста для этих трёх траекторий, мс | Все испытанные дозы прошли |','|---:|---:|---:|---|']
for i,p in points.items():
    rc=p['right_censored_on_all_three'];lines.append(f"| {i} | {p['routes_with_qualified_bounds']} | {f(p['conservative_passing_age_ms'])} | {('да' if rc else 'нет') if rc is not None else '—'} |")
success=sum(r['baseline_qualified'] for r in rows.values())
changes=[r['trials'][0]['probe_yaw_innovation'] for r in rows.values()]
real=[q for r in rows.values() for q in r['trials'] if q['dose_ms']>0];exc=sum(q['valid'] and not q['regular_pass_within4'] for q in real)
lines+=['',f'Нулевой физический контроль воспроизвёл исходную траекторию, управляющие отсчёты и байты RGB по критериям регистрации в {success}/9 точках. Во всех проверках изменения нормальной зрительной yaw-команды в момент развилки составили {f(min(changes),5)}–{f(max(changes),5)} рад/с. При штатном удержании порог пересечён в {exc}/{len(real)} испытаниях. Искусственный положительный контроль оценивает чувствительность четырёхпиксельного критерия к известному повороту и сам не задаёт реальный дедлайн.','',
    'Если все дозы конкретной точки прошли, верхний предел допустимой задержки остаётся неизвестным. При неподтверждённой чувствительности или нарушении воспроизведения таблица оставляет соответствующую общую границу пустой. Для 897 из 900 кадров каждого маршрута приписываемый ему отдельный срок по этому опыту отсутствует. Из опыта нельзя получить процент соблюдения всех индивидуальных дедлайнов длинной серии.','',
    '[Зарегистрированный протокол](design.json) · [Фиксация](registration.sha256) · [Исправление вызова построения оптики](scoring-amendment.md) · [Проверка исходных кадров](offline-qa.json) · [Все показатели и доказательства совпадения](results.json) · [Пофазные записи](scored/) · [Физические ветви](cases/) · [SHA-256 файлов](result-sha256.txt)']
(ROOT/'REPORT.md').write_text('\n'.join(lines)+'\n')
files=[ROOT/n for n in ('registration.sha256','results.json','REPORT.md','summarize.py','scoring-amendment.md','scoring-amendment.sha256','score_fixed.py','offline_schedule_qa.py','offline-schedule-qa.json','measurement.log','station-release-utc.txt')]
files+=list((ROOT/'scored').glob('*.json'))+[f for f in (ROOT/'cases').rglob('*') if f.is_file()]
with (ROOT/'result-sha256.txt').open('w') as out_file:
    for file in sorted(files):
        with file.open('rb') as src:h=hashlib.file_digest(src,'sha256').hexdigest()
        out_file.write(h+'  '+str(file.relative_to(ROOT))+'\n')
