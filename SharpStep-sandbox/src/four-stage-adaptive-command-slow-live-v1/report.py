from pathlib import Path
import math,statistics,time
import numpy as np
from receipts import H,read
from predictor import ARMS
while not (H/'pair-witness.json').is_file():time.sleep(2)
d=read(H/'results.json');shadow=read(H/'shadow.json');s=read(H/'pair-witness.json');cases=d['cases']
assert len(cases)==24 and len(s)==6 and len(shadow)==24 and sum(z['verified'] for z in shadow.values())==1728
def fmt(x,n=2):return 'н/д' if x is None else f'{x:.{n}f}'.replace('.',',')
def measure(group,key):
    vals=[c['time'][key] for c in group]
    return None if None in vals else statistics.mean(vals)
def cib(v,n=2):return f"{fmt(v['mean'],n)} [{fmt(v['lo'],n)}, {fmt(v['hi'],n)}]"
def main():
    lines=['# Адаптивная потоковая камера с командной MLP и редкими показаниями','']
    g=d['groups'];wa=g['A-MLP/V-gyro'];bg=g['A-MLP/B-gyro'];bs=g['A-MLP/B-shared']
    passed=[a for a,v in g.items() if v['complete']]
    mask=lambda v:sum(v['gates'].values())
    lines+=['**'+('Все совместные условия выполнены для '+', '.join(passed)+'.' if passed else 'Ни одно из четырёх сравнений не выполнило все совместные условия.')+'**',
        '',f"На шести новых независимых состояниях Go2 команда корпуса и 12 суставных целей подавались в замороженную MLP. Две богатые ветви использовали ту же многоканальную регрессию и калиброванный гироскоп, одна сразу обрабатывала RAW (Б-gyro), другая могла ждать после последней строки (В-gyro). У Б-shared та же командная MLP с заменой угловой скорости по свежему гироскопу. Датчики 10/20/10 Гц, по 20 мс доставки, полпериода, камеры в фазе 0. На каждой ветви собственный прогноз и предыдущая собственная фотометрия устанавливали выдержку из 4/8/12/16 мс, 12 мс сканирования, 30 FPS, привод 50 Гц. Настройки и веса зарегистрированы до новых результатов.",
        '',f"A против В получил {mask(wa)}/6 численных границ; против немедленного Б-gyro — {mask(bg)}/6, против немедленного Б-shared — {mask(bs)}/6. До применения 12D выигрыш A составил {cib(wa['intervals']['gain_motor'])} мс против В, {cib(bg['intervals']['gain_motor'])} мс против Б-gyro и {cib(bs['intervals']['gain_motor'])} мс против Б-shared. В таблице время положительно, если левый вариант быстрее. В PSNR и удержании положительная разность выгодна левому, в EPE выгодна отрицательная. Интервалы парные, по шести стартам, единичные кадры не считаются независимыми.",
        '',(H/'tables.md').read_text().strip(),'','### Доставка и выбор выдержки','',
        '| Метод | Выдержки 4 / 8 / 12 / 16 мс | p95 до RGB, мс | p95 до 12D, мс | До 33⅓ мс / 360 | Приняты / метка | Свежие измерения всех каналов к RAW / к решению |','|---|---:|---:|---:|---:|---:|---:|']
    arms={}
    for a in ARMS:
        z=[v for k,v in cases.items() if k.endswith('-'+a)];arms[a]=z
        count=lambda k:sum(v[k] for v in z)
        exp='/'.join(str(sum(v['witness']['exposure'][str(ms)] for v in z)) for ms in (4,8,12,16))
        sensor='—' if a=='A-MLP' else f"{sum(v['sensor']['fresh_at_raw'] for v in z)} / {sum(v['sensor']['fresh_at_cut'] for v in z)}"
        lines.append(f"| {a} | {exp} | {fmt(measure(z,'ready_ms'))} | {fmt(measure(z,'applied_ms'))} | {count('timely')}/360 | {count('selected')} / {count('marker')} | {sensor} |")
    vz=arms['V-gyro'];delayed=sum(v['witness']['wait_timeouts'] for v in vz)
    lines+=['',f"В-gyro достиг предельного срока ожидания на {delayed}/360 назначенных кадрах. Текущий кадр оценивался с теми показаниями, что были доставлены к зарегистрированному cutoff. Для всех ветвей в results.json есть PRE/POST возраст последней использованной величины по каналу, локальная ошибка движения, число свежих гироскопов и время чистого ожидания после RAW. Фактический свет и доза использованы при пересчёте по выбранной выдержке. Сопоставление изображений после этапов характеризует собственную реализованную траекторию. Причинный вклад одной выдержки по этим проездам отдельно не оценивается.",'','### Движение и ступени обработки','',
        '| Метод | Средняя маршрутная PRE RMSE угловой скорости, рад/с | POST RMSE, рад/с | Пригодный gyro PRE / POST | RAW → геометрия, дБ | Геометрия → POST, дБ |','|---|---:|---:|---:|---:|---:|']
    for a,z in arms.items():
        av=lambda v:statistics.mean(v)
        delta=lambda p1,p2:av(v['photo'][p2]['scene_full']-v['photo'][p1]['scene_full'] for v in z)
        usable='—' if a=='A-MLP' else f"{sum(v['witness']['pre']['gyro_supported'] for v in z)} / {sum(v['witness']['post']['gyro_supported'] for v in z)}"
        lines.append(f"| {a} | {fmt(av(v['witness']['pre']['angular_rmse_rads'] for v in z),3)} | {fmt(av(v['witness']['post']['angular_rmse_rads'] for v in z),3)} | {usable} | {fmt(delta('raw','warp'),3)} | {fmt(delta('warp','post'),3)} |")
    lines+=['','### Полный кадр и реальный моторный такт','',
        '| Левый / соперник | Раньше / тот же / позже / без пары по ID | Пар в темпе | Стартов с общей геометрией |','|---|---:|---:|---:|']
    for k,v in g.items():
        x=v['tick_counts'];lines.append(f"| {k} | {x['earlier']}/{x['same']}/{x['later']}/{x['missing']} | {v['engineering_pairs']}/6 | {v['supported']}/6 |")
    failed=[k for k,v in cases.items() if not v['engineering']];nf=sum(v['stability'] for v in cases.values());nr=sum(len(v['resets']) for v in cases.values());nc=sum(v['selected'] for v in cases.values());nm=sum(v['marker'] for v in cases.values())
    lines+=['',f"Станционный темп прошли {24-len(failed)}/24, диагностические высота в мировой системе и наклон — {nf}/24; сбросов среды {nr}. "+('Не прошедшие темп ветви сохранены: '+', '.join(failed)+'.' if failed else 'Все ветви вошли в основные числа.'),
        '',f"Моторный цикл прочитал {nc}/1440 назначенных полных RGB при записи 12 целей суставов, для {nm} распознан маркер. Пары без квитанции вошли с бесконечным индивидуальным временем. Для принятых изображений подтверждены полные байты, запись целевых углов и состояние PhysX на следующем 5-мс тике. Время физической реакции после этой записи и последний безопасный момент манёвра не измерены.",
        '',f"Проверены начальные состояния шести семейств и первые общие оптические захваты. Независимый от потоковой камеры пересчёт по физическим позам подтвердил все 1728 полных линейных кадров, ADC14, RAW, геометрию и POST. Повторное применение замороженных предикторов к зарегистрированным реальным приёмам подтвердило {sum(v['witness']['predictions_verified'] for v in cases.values())} назначенных PRE/POST-оценок. В A журнал received.npz содержит только команды корпуса и суставные цели. Оптическая яркость прошлых собственных кадров общедоступна всем четырём контроллерам экспозиции.",
        '','- [Протокол и замороженные условия](DESIGN.md)','- [Пары на независимых стартах](route-results.csv)','- [Полные интервалы, времена, причины потерь, возраст датчиков](results.json)','- [Архивы исходных байтов и контрольные суммы](bytes-index.json)','- [Побайтовый оптический аудит](shadow.json)','- [Проверка совпадения исходных состояний](pair-witness.json)']
    (H/'README.md').write_text('\n'.join(lines)+'\n')
if __name__=='__main__':main()
