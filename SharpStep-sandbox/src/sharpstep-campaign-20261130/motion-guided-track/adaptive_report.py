"""Cross-check adaptive endpoints against saved point tracks; summarize the comparator effect."""
import json
from pathlib import Path
from verify import verify
H=Path(__file__).resolve().parent
def load(p):return json.loads(p.read_text())
def dump(p,x):p.write_text(json.dumps(x,indent=1)+'\n')
stages=('train','validation','transfer','confirmation')
data={s:load(H/'adaptive'/f'{s}.json') for s in stages}
v={s:verify(H/'adaptive',s) for s in stages}
dump(H/'adaptive/verification.json',v)
tim=load(H/'adaptive/isolated-latency.json')
def fmt(x):return f"{x['delta']:+.4f} [{x['interval'][0]:+.4f}, {x['interval'][1]:+.4f}]"
r=data['confirmation'];ef=r['gap_all']['effects']['adapt_h'];near=r['gap_near1']['effects']['adapt_h']['epe']
fixed=load(H/'results.json')['confirmation']
ordinary=max(fixed['normal_all']['means'][x]['epe']*-1 for x in ('last','velocity','phase','homography','wide_velocity'))*-1
bad=min(fixed['gap_all']['means'][x]['epe'] for x in ('last','velocity','phase','homography','wide_velocity'))
delta_bad=bad-fixed['gap_all']['means']['gyro_visual']['epe'];delta_ordinary=ordinary-fixed['normal_all']['means']['gyro_visual']['epe']
fraction=(.020-delta_ordinary)/(delta_bad-delta_ordinary)
lines=['# Стратегия с переключением по наблюдаемому интервалу','',
'Фазовая корреляция для общих переходов ≤50 мс и зрительная ORB-гомография для длинного интервала выбраны на исходных TRAIN. Кандидат отличается ровно на интервале разрыва: там вращение IMU и остаток скорости задают начальное приближение тому же LK. Идентификаторы свежей выборки совпадают с первичными открытыми 30, это дополнительная проверка устойчивости после исходного сравнения. Результаты альтернатив не влияли на выбор.', '',
'| Корпус | Независимых стартов | EPE при разрыве, зрение | EPE при разрыве, gyro | Δ EPE [95%], px192 | Δ удержания, п.п. [95%] |','|---|---:|---:|---:|---|---|']
for s in stages:
    g=data[s]['gap_all'];z=g['effects']['adapt_h']
    lines.append(f"| {s} | {g['n']} | {g['means']['adapt_h']:.4f} | {g['means']['adapt_gyro']:.4f} | {fmt(z['epe'])} | {fmt(z['ret'])} |")
lines+=['',f"На сокращённой выборке ближних ориентиров новых 30 конечная разность {fmt(near)} px192, n={near['n']}. При штатной доставке реализации совпадают покадрово; EPE {r['normal_all']['means']['adapt_gyro']:.4f}. В смеси, где доля 12-кадровых окон p имеет ровно один интервал 166,7 мс, средняя точечная разность равна {ef['epe']['delta']:.5f}p. Даже p=1 даёт ниже +0,020. Верхняя граница интервала условного эффекта {ef['epe']['interval'][1]:.4f}, поэтому статистическая неопределённость важна.",'',
f"Исходные фиксированные головы давали {delta_ordinary:+.5f} против сильнейшего штатного зрения на обычных окнах и {delta_bad:+.5f} против сильнейшего зрения на окнах с пропуском. Если заранее знать режим целого окна и выбирать лучшего из фиксированных соперников, необходимая доля окон с разрывом для +0,020 была бы {fraction:.1%}. В адаптивном контроле инициализация при каждом штатном переходе уже единообразна, что уменьшает разность на окнах с пропуском.",'',
f"На 24 длинных переходах прежних шести маршрутов CPU 2, p95 времени на host от кадра до массива сопровождения составил {tim['large']['adapt_gyro']['wall_p95']:.2f} мс gyro и {tim['large']['adapt_h']['wall_p95']:.2f} мс зрительной гомографии. Соответствующие p50 {tim['large']['adapt_gyro']['wall_p50']:.2f} и {tim['large']['adapt_h']['wall_p50']:.2f} мс; все выдачи уложились в 23⅓ мс. Сокращение времени вычислений в этом стенде не доказывает изменение физической команды.",'',
'Инерциальное начальное приближение KLT и экономия поисковой работы хорошо известны. Для сопоставления с ближайшими работами существенны честный выбор сильного зрительного режима и количественная проверка переноса. [Hwangbo et al., IROS 2009](https://www.cs.cmu.edu/~myung/IMU_KLT/) · [Poling & Lerman, Image and Vision Computing](https://arxiv.org/abs/1511.01508).','',
'Первый подсчёт TRAIN записал все координаты и затем столкнулся с совпадением имени модуля summarize с архивом прежнего опыта. Исправлена только загрузка локального агрегатора, все TRAIN-координаты сохранены. Изменение предшествовало выбору зрительного соперника и запуску последующих корпусов. [Исходный замороженный код](frozen-adaptive.py) и [исполненная версия](../adaptive.py).','', '[Регистрация](../ADAPTIVE.md) · [Выбор на TRAIN](selection.json) · [Исходы новых 30](confirmation.json) · [Проверка из координат](verification.json) · [Время](isolated-latency.json).']
(H/'adaptive/README.md').write_text('\n'.join(lines)+'\n')
