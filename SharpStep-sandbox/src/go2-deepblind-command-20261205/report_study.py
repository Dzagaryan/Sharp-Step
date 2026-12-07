"""Publish the Go2 study from frozen frame scores and checkpoint selections."""
import csv
import html
import os
import subprocess
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image

from envrun import ROOT
from data import read, dump
from publish_results import ARCH, INPUTS, build as publish_table

EXPORT = Path(os.environ.get("SHARPSTEP_REPORT_PATH", ROOT.parents[3] / "exports" / "SharpStep-Go2-DeepBlind-команды-2026-12-05.pdf")).resolve()
SPLITS = {"fresh": "Основной тест", "reversal": "Развороты и торможение"}
ARCHITECTURES = ("consistency", "inverse")


def csv_rows(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def fmt(value, digits=2, sign=False):
    return format(float(value), ("+" if sign else "") + "." + str(digits) + "f").replace(".", ",").replace("-", "−")


def interval(row, digits=2):
    return f'{fmt(row["gain"], digits, True)}% [{fmt(row["low"], digits, True)}; {fmt(row["high"], digits, True)}]'


def p(content):
    return f"<p>{content}</p>"


def detail(content):
    return f'<span class="detail">{content}</span>'


def table(title, columns, rows):
    heads = "".join(f'<th scope="col">{c}</th>' for c in columns)
    lines = []
    for label, *values in rows:
        cells = "".join(f"<td>{value}</td>" for value in values)
        lines.append(f'<tr><th scope="row">{label}</th>{cells}</tr>')
    return f"<table><caption>{title}</caption><thead><tr>{heads}</tr></thead><tbody>{''.join(lines)}</tbody></table>"


def file_link(relative, label):
    path = ROOT / relative
    return f'<a href="{html.escape(path.as_uri())}">{html.escape(label)}</a>'


def compare_architectures(split, seeds):
    """Match route families and training seeds before resampling the paired test outcomes."""
    values = {}
    for r in csv_rows(ROOT / "results" / split / "family-means.csv"):
        if r["condition"] == "native" and r["group"] == "strong":
            values.setdefault(r["model"], {}).setdefault(r["family"], {})[int(r["seed"])] = float(r["mse"])
    out = {}
    for arm in "ABCD":
        base, new = (values[f"{arch}-{arm}"] for arch in ARCHITECTURES)
        assert base.keys() == new.keys()
        families = sorted(base)
        for group in (base, new):
            assert all(set(group[f]) == set(seeds) for f in families)
        x, y = [np.array([np.mean([group[f][s] for s in seeds]) for f in families]) for group in (new, base)]
        draws = np.random.default_rng(128886).integers(len(families), size=(20000, len(families)))
        low, high = np.percentile(100 * (1 - x[draws].mean(1) / y[draws].mean(1)), [2.5, 97.5])
        out[arm] = dict(gain=100 * (1 - x.mean() / y.mean()), low=low, high=high)
    return out


def main_comparison(gains, lock, profile, arch_checks):
    scores = {(r["model"], r["condition"], r["group"]): r for r in csv_rows(ROOT / "results/fresh/main.csv")}
    rows = []
    for arm, previous in zip("ABCD", (None, "A", "B", "C")):
        row = [INPUTS[arm]]
        for arch in ARCHITECTURES:
            r = scores[f"{arch}-{arm}", "native", "strong"]
            cell = "<b>" + fmt(r["mse"], 3) + "</b>"
            if previous:
                cell += detail(interval(gains["fresh"][f"{arch}_{arm}_vs_{previous}", "strong"], 3))
            cell += detail(f'PSNR {fmt(r["psnr"])} · SSIM {fmt(r["ssim"],4)}')
            if lock["selected"][arm] == arch:
                pr = profile[arm]
                cell += detail(f'{fmt(pr["total"]/1e6,3)} млн · {fmt(pr["ms_p50"],1)} мс')
            row.append(cell)
        row.append(interval(arch_checks["fresh"][arm], 2))
        rows.append(row)
    body = p("DeepBlind восстанавливает целую картинку Go2 после закрытия затвора. Датчики вместе с траекторией снизили MSE на 1–2% на сильных кадрах двух независимых выборок. Команды сверх датчиков не дали целевых 5%. На одних весах небольшой эффект команд прошёл преимущественно через траекторию. При штатных датчиках адаптивное доверие изменило MSE на тысячные доли процента или меньше.")
    body += table("Основное сравнение · 927 сильных кадров, 18 семейств маршрутов",
                  ["Что получает DeepBlind", "Повторное размытие", "Фильтрация на трёх глубинах", "Снижение MSE у фильтрации относительно повторного размытия"], rows)
    body += p("<b>Вниз по столбцу меняются входы.</b> Жирным указана ошибка картинки (MSE, меньше — лучше). Процент под ней — снижение ошибки относительно предыдущей строки той же надстройки. Траектория камеры помогла обеим. Прямая подача показаний датчиков поверх траектории помогла только повторному размытию. При добавлении команд оба интервала включают ноль.")
    body += p("<b>Вдоль строки меняется надстройка.</b> Последний столбец сравнивает фильтрацию с повторным размытием. На одной картинке точнее повторное размытие. На картинке с траекторией камеры на основном тесте выиграла фильтрация. Для двух нижних строк данных недостаточно, чтобы выбрать надстройку по различию MSE.")
    body += p("Траекторию предсказывает отдельная сеть по датчикам, в последней строке также по командам. «Датчики» среди входов DeepBlind означают прямую передачу истории IMU, суставов, контактов и положений стоп. На следующих страницах плюс всегда означает уменьшение MSE. В квадратных скобках — парный 95%-й интервал по семействам.")
    body += p("PSNR приведён в дБ. Время одного кадра на RTX 5090 и размер всей системы измерены для четырёх вариантов, выбранных по валидации. Полная спецификация доступна в "+file_link("results/main-table.csv","results/main-table.csv")+".")
    return body


def route_comparison(matched, lock):
    labels = {"strong":"Сильное движение", "quiet":"Спокойные кадры", "all":"Весь поток",
              "change":"Скачок команды", "strong_change":"Сильное движение со скачком команды"}
    arch = ARCH[lock["selected"]["C"]]
    body = p(f'<b>Модель во всех строках — DeepBlind с надстройкой «{arch}».</b> Все версии обучены отдельно. На вход подают один и тот же смазанный кадр и перечисленные ниже сигналы. На выходе — восстановленная RGB-картинка 384 × 216. MSE сравнивает её с резким эталоном.')
    body += '<ol class="input-list">' + "".join("<li>"+INPUTS[arm]+"</li>" for arm in "ABCD") + '</ol>'
    body += p("В версиях 2 и 3 траектория одна и та же, предсказана по датчикам. В версии 3 сырые датчики поданы также прямо в DeepBlind. В версии 4 команды поданы в обе сети.")
    rows = []
    for split, cohort in SPLITS.items():
        for group, label in labels.items():
            traj, raw, cmd = [matched[split,group,key] for key in ("B_vs_A","C_vs_B","D_vs_C")]
            if group == "strong":
                label = f'<b class="cohort">{cohort}</b>' + label
            counts = f'{traj["frames"]} / {traj["routes"]} / {traj["families"]}'
            rows.append([label, counts, interval(traj,2), interval(raw,3), interval(cmd,3)])
    body += table("Снижение MSE картинки относительно предыдущего набора входов, 95% ДИ",
                  ["Условия движения", "Кадры / маршруты / семейства", "1 → 2<br>Добавили траекторию камеры",
                   "2 → 3<br>Добавили сырые датчики", "3 → 4<br>Добавили команды"], rows)
    body += p("<b>На сильном движении</b> основной выигрыш дала траектория. Сырые датчики добавили небольшой выигрыш сверх неё. Для команд оба интервала включают ноль.")
    body += p("Сильное движение — от 4,37 пикселя за выдержку. Скачок команды — от 0,10 рад/с за 100 мс. Весь поток включает первые восемь кадров. MSE каждой пары приведены в "+file_link("results/matched-route-inputs.csv","построчных результатах")+".")
    return body


def command_paths(gains):
    def effect(key, split, group="strong"):
        return interval(gains[split][key, group], 3)
    cases = [("Только предсказатель траектории", "pose_only_vs_off"),
             ("Только прямой вход DeepBlind", "direct_only_vs_off"), ("Оба пути вместе", "true_vs_both_off")]
    rows = [[label, effect(key,"fresh"), effect(key,"reversal")] for label,key in cases]
    body = p("Здесь одна обученная модель с фильтрацией на трёх глубинах восстанавливает одну и ту же картинку. Базовый режим — «Картинка + датчики + траектория камеры», команды выключены в обеих сетях. Слева в таблице указано, куда подали команды относительно этой базы.")
    body += table("Что меняется при включении команд на фиксированных весах",
                  ["Где доступны команды", "Основной тест, сильные кадры", "Развороты, сильные кадры"], rows)
    body += p("<b>Через траекторию</b> команды немного уменьшили MSE в обеих выборках. У прямой подачи команд в DeepBlind на основной выборке интервал включает ноль, на разворотах ошибка выросла. У совместного включения обоих путей эффект меньше 0,04% даже по верхним границам интервалов.")
    body += "<h2>Какой вид команды помогал</h2>"
    body += p("В полном наборе «Картинка + датчики + команды + траектория камеры» по очереди отключали один вид команд в обеих сетях. На основном тесте наиболее ясный вклад дали задания суставов — "+effect("true_vs_no_target","fresh")+". Для скорости корпуса и плана интервалы включали ноль. На независимых разворотах скорость корпуса дала "+effect("true_vs_no_body","reversal")+", интервал для заданий суставов включал ноль, а при добавлении плана ошибка немного выросла.")
    body += p("На кадрах со скачком угловой скорости вклад самой команды скорости составил "+effect("true_vs_no_body","fresh","change")+" в основном тесте и "+effect("true_vs_no_body","reversal","change")+" на разворотах. Интервалы в разбивках по источникам и режимам номинальные, без поправки на число сравнений.")
    body += "<h2>Имеет ли значение, чья команда подана</h2>"
    body += p("На основном тесте правильная команда относительно команды другого маршрута со сходной амплитудой дала "+effect("true_vs_donor","fresh")+". Своевременная доставка того же пакета плана относительно задержки 250 мс дала "+effect("true_vs_late","fresh")+". На разворотах интервал для своевременности плана включал ноль.")
    return body


def diagnostics(gains, arch_checks):
    def effect(key, split="fresh", digits=3):
        return interval(gains[split][key, "strong"], digits)
    families = {}
    for r in csv_rows(ROOT/"geometry-results/fresh.csv"):
        if r["strong"] == "1" and r["method"] == "feature" and r["condition"] in ("sensors","commands"):
            families.setdefault(r["condition"], {}).setdefault(r["family"], []).append(float(r["ray_mse_px384"]))
    rms = {k:np.sqrt(np.mean([np.mean(v) for v in group.values()])) for k,group in families.items()}
    body = "<h2>Сколько добавляет точное движение камеры?</h2>"
    body += p(f'К закрытию затвора ошибка проекции по датчикам на сильных кадрах составляла {fmt(rms["sensors"],3)} пикселя при ширине 384, по датчикам и командам — {fmt(rms["commands"],3)}. Медианный возраст последнего измерения IMU при закрытии затвора составил 1,67 мс.')
    body += p("Для входов «Картинка + траектория камеры» отдельно обучили модели на пяти истинных позах симулятора и на предсказанных позах. При переходе к истинной траектории повторное размытие дало "+effect("consistency_oracle_vs_sensor")+" на основном тесте и "+effect("consistency_oracle_vs_sensor","reversal")+" на разворотах. На основном тесте у фильтрации на трёх глубинах получилось "+effect("inverse_oracle_vs_sensor")+". Даже точные позы дали малый дополнительный выигрыш в этих надстройках.")
    body += "<h2>Помогло ли взвешивать надёжность датчиков?</h2>"
    body += p("У полной модели «Картинка + датчики + команды + траектория камеры» заменили обученные коэффициенты доверия их средними по валидации. При штатных датчиках адаптивное взвешивание дало "+effect("adaptive_vs_constant",digits=4)+" на основном тесте и "+effect("adaptive_vs_constant","reversal",4)+" на разворотах. Сравнение отдельно обученных временных сетей с механизмом и без него на основном тесте дало "+effect("trust_vs_temporal")+". Практического выигрыша при штатной работе не обнаружено.")
    stress = {(r["split"],r["perturbation"],r["comparison"]):r for r in csv_rows(ROOT/"results/stress-components.csv")}
    body += p("При искусственной задержке IMU на 20 мс и суставных измерений на 30 мс MSE модели с доверием выросла на "+fmt(-float(stress["fresh","delay","perturbed_vs_nominal"]["gain"]),2)+"% на основном тесте. Отдельные проверки потерь и шума, а также совместное ухудшение датчиков приведены в "+file_link("results/stress-components.csv","данных по отдельным помехам")+" и "+file_link("results/fresh/gains.csv","общем файле сравнений")+".")
    body += "<h2>Можно ли объяснить выигрыш одной архитектурой?</h2>"
    control = next(r for r in csv_rows(ROOT/"architecture-control/gains.csv") if r["split"]=="fresh" and r["reference"]=="oldrgb-A")
    body += p("При входе «Картинка» новую надстройку с повторным размытием сравнили с прежней RGB-надстройкой, переобученной с тем же бюджетом. Снижение MSE составило "+interval(control)+". При правильных датчиках относительно подмены показаниями чужого маршрута на фиксированных весах модели «Картинка + датчики + траектория камеры» получилось "+effect("C_right_vs_foreign_sensors")+". Подмена проверяет, использует ли модель согласованные показания. Выигрыш от добавления датчиков измеряется сравнением с RGB.")
    body += p("В независимой серии с разворотами фильтрация при входе «Картинка + траектория камеры» дала "+interval(arch_checks["reversal"]["B"])+" относительно повторного размытия. Преимущество этой надстройки на основном тесте при таком входе отдельно на разворотах не подтвердилось.")
    return body


def example_figure(primary):
    samples = [(f.parent, read(f)) for f in sorted((ROOT/"examples").glob("*/frame.json"))]
    grid = ['<div class="examples"><div></div>']
    for folder, info in samples:
        grid.append(f'<div class="sample">{html.escape(info["key"])}<br>Кадр {info["frame"]} · {fmt(info["strength"],1)} пикс.</div>')
    labels = {"raw":"Смазанная картинка", "sharp":"Резкий эталон", **INPUTS}
    for key,label in labels.items():
        name = label
        if key in primary:
            name += detail(ARCH[primary[key].split("-")[0]])
        grid.append('<div class="sample-label">'+name+'</div>')
        for folder, _ in samples:
            crop = folder / (key+"-crop.png")
            with Image.open(folder/(key+".png")) as im:
                im.crop((136,64,248,152)).save(crop)
            grid.append(f'<img src="{crop.as_uri()}" alt="{html.escape(label)} · {html.escape(folder.name)}">')
    grid.append("</div>")
    return (p("В каждом столбце показана одна область 112 × 88 пикселей одного кадра. Взяты первые три семейства основного теста. В каждом выбран кадр поворотной ветви с самым длинным следом смаза. Выбор сделан по движению камеры до сравнения качества восстановления.")+
            "".join(grid)+p("Обработанные кадры, резкие эталоны и исходные изображения в полном разрешении доступны в "+file_link("examples","каталоге examples")+". Выводы о небольших различиях между надстройками основаны на парных оценках всех сильных кадров."))


def protocol():
    return (
        "<h2>Данные и момент принятия решения</h2>"+
        p("Один кадр линейного RGB8 размером 384 × 216, выдержка 20 мс. Доступны показания и команды, уже доставленные к закрытию затвора. Предсказатель оценивает пять поз камеры, прошлые измерения и команды охватывают 200 мс. Записанные входы проверены воспроизведением пакетов по времени их доставки.")+
        p("Эталонные позы симулятора задают силу движения. Для 63 лучей на глубине 1 м измерена длина пути за выдержку. Порог 4,37 пикселя соответствует 80-му процентилю прежней обучающей выборки и зафиксирован до новых проверок. Весь поток включает 9 000 кадров из 30 независимых семейств. Две ветви каждого семейства имеют общие начальные условия и сцену.")+
        "<h2>Как обучали и что не сработало</h2>"+
        p("Исходные веса DeepBlind одинаковы. В обучающей выборке 6 976 кадров, из них 1 394 сильных, на валидации 288 и 87 соответственно. Каждую надстройку дообучали 840 шагов по четыре фрагмента 96 × 96. Первые 120 шагов основа заморожена. У сравниваемых моделей для каждого seed совпадали кадры, фрагменты и бюджет обучения. Исторический тест из 576 кадров служил для воспроизведения предыдущего результата.")+
        p("Проверили пространственные карты в двух масштабах декодера, временные энкодеры показаний и команд, разность заданных и измеренных углов, номинальное движение по команде и адаптивное доверие. После слабой реакции на точную траекторию испытали локальные фильтры Винера на глубинах 0,6, 1,5 и 4 м, а также обратное размытие восстановленной картинки для уточнения результата. Итоги поиска — "+file_link("results/trials.csv","88 запусков")+", причины решений — "+file_link("experiment_log.txt","журнал экспериментов")+".")+
        "<h2>Как получены проценты и интервалы</h2>"+
        p("Снижение ошибки = 100 × (1 − MSE проверяемой модели / MSE базы). Сначала усреднены кадры внутри семьи и результаты трёх обучений. Семьи имеют одинаковый вес. Для 95%-го интервала 20 000 раз выбирались с возвращением целые семьи, обе модели оценивались на одной выборке. Разброс относится к семьям маршрутов при трёх фиксированных комплектах весов. Сравнение надстроек в пределах каждой строки добавлено при пересмотре отчёта, интервалы для него и подгрупп приведены без поправки на множественные сравнения.")+
        p("Архитектуры для основных входов и веса зафиксированы до открытия обоих тестов. При записи дополнительных разворотов две попытки прервал автоматический сброс при падении. С теми же seed записаны полные повторы с физическими контактами. Для двух пар оптический пол опущен на 0,168 и 0,190 м. Взяты все подходящие кадры, включая падения. Перенос результатов на физического Go2 требует отдельной проверки."))


def materials(gains):
    return (
        "<h2>Какая часть подхода уже исследована</h2>"+
        p('Mustaniemi и соавторы обучали DeepGyro на картинке и поле из гироскопа. Их RGB-модель DeepBlind дала исходные веса этого эксперимента. GyroDeblurNet уточняет поле по гироскопу и изображению. В GimbalBlur опубликован прямой пример дообучения предобученной гироскопической сети на 12 276 парах кадров. <a href="https://arxiv.org/abs/1810.00986">DeepGyro</a> · <a href="https://openaccess.thecvf.com/content/CVPR2025/papers/Yang_Gyro-based_Neural_Single_Image_Deblurring_CVPR_2025_paper.pdf">GyroDeblurNet</a> · <a href="https://akionu.github.io/GimbalBlur/static/paper/GimbalBlur_supp.pdf">GimbalBlur, дополнительный материал</a>.')+
        p('Расчёт ядра смаза по плану робота описан для камеры на манипуляторе. У четвероногих роботов команды и проприоцепцию применяли для оценки движения. Здесь проверяется другой вопрос — насколько уже доставленные команды улучшают восстановление одного полного RGB-кадра сверх фактических измерений. <a href="https://patents.google.com/patent/US20210187747A1/en">Патентная публикация о камере манипулятора</a> · <a href="https://proceedings.mlr.press/v270/wasserman25a.html">Legolas</a> · '+file_link("literature.txt","полный обзор источников")+'.')+
        "<h2>Где найти числа и воспроизвести результат</h2>"+
        p("Код, окружение, команды запуска и восстановление одного кадра — "+file_link("README.md","README.md")+". Зарегистрированные условия — "+file_link("protocol.txt","protocol.txt")+", зафиксированный выбор — "+file_link("freeze.json","freeze.json")+", пути к весам — "+file_link("results/selected-weights.csv","results/selected-weights.csv")+".")+
        p("Параметры, время и вторичные метрики всех выбранных вариантов — "+file_link("results/main-table.csv","results/main-table.csv")+". Все 14 архивных моделей оценены на тех же сильных кадрах. Относительно прежней DeepBlind с входами «Картинка + траектория камеры» новая модель с теми же входами дала "+archive_gain()+". Остальные модели и интервалы — "+file_link("results/archived-comparison.csv","results/archived-comparison.csv")+".")+
        p("Парные оценки всех вмешательств — "+file_link("results/fresh/gains.csv","results/fresh/gains.csv")+" и "+file_link("results/reversal/gains.csv","results/reversal/gains.csv")+". В этих же каталогах лежат выборки по семьям, отдельным seed и полному потоку. "+file_link("scores","Покадровые оценки")+" и "+file_link("cold-scores","первые кадры каждой записи")+" доступны отдельно.")+
        "<h2>Какой вывод поддерживает эксперимент</h2>"+
        p("В основном сравнении «Картинка» → «Картинка + датчики + траектория камеры» обе модели используют повторное размытие. Снижение MSE составило "+interval(gains["fresh"]["matched_C_vs_A","strong"])+" в основном тесте и "+interval(gains["reversal"]["matched_C_vs_A","strong"])+" на разворотах. Отдельный вклад каждого входа при этой надстройке приведён на стр. 2.")+
        p("Если для каждого набора входов выбрать лучшую по валидации надстройку, «Картинка + датчики + траектория камеры» использует повторное размытие, а «Картинка + датчики + команды + траектория камеры» — фильтрацию на трёх глубинах. Полная модель дала "+interval(gains["fresh"]["strongest_D_vs_C","strong"])+" и "+interval(gains["reversal"]["strongest_D_vs_C","strong"])+" соответственно на двух выборках. Этот результат включает смену надстройки. Порог 5% оказался выше обеих верхних границ."))


def archive_gain():
    row = next(r for r in csv_rows(ROOT/"results/archived-comparison.csv")
               if r["split"]=="fresh" and r["model"]=="blind-a2-w16")
    return interval({k:row["best_"+k] for k in ("gain","low","high")})


CSS = """
@page{size:A4;margin:0} *{box-sizing:border-box}
body{margin:0;color:#192f34;font:10.4pt/1.43 "DejaVu Sans",sans-serif}
section{width:210mm;min-height:296mm;padding:13mm 14mm 16mm;position:relative;break-after:page}
section:last-child{break-after:auto}
header{font-size:8pt;letter-spacing:.4px;color:#326c78;border-bottom:1px solid #a9c1c3;padding-bottom:3mm}
h1{font-size:21pt;line-height:1.13;margin:6mm 0 4mm}
h2{font-size:13pt;margin:5mm 0 1.5mm}p{margin:2.5mm 0 3mm}.input-list{margin:2mm 0 3mm;padding-left:7mm}.input-list li{padding-left:1mm}
table{width:100%;border-collapse:collapse;font-size:8.6pt;line-height:1.32;margin:4mm 0}
caption{text-align:left;font-size:11pt;font-weight:bold;margin-bottom:2mm}
td,th{padding:1.8mm 1.3mm;text-align:left;vertical-align:top;border-bottom:1px solid #cedbdd}
section:nth-of-type(2) th,section:nth-of-type(2) td{padding:1mm 1.2mm}section:nth-of-type(2) h1{margin-top:5mm}section:nth-of-type(2) p{margin:2mm 0}
section:first-child table{table-layout:fixed}section:first-child thead th:first-child{width:26%}section:first-child thead th:last-child{width:24%}
thead th{background:#e2edef;color:#184751}tbody th{font-weight:normal}.detail{display:block;color:#465b60;font-size:7.7pt;margin-top:.7mm}
.cohort{display:block;color:#215b66;font-size:9pt;margin-bottom:1mm}
.examples{display:grid;grid-template-columns:1.35fr repeat(3,1fr);gap:2mm 3mm;align-items:center;margin:4mm 0}
.examples img{width:100%;height:26mm;object-fit:contain;background:#edf1f0;image-rendering:pixelated}
.sample,.sample-label{font-size:8.8pt;line-height:1.25}.sample{font-weight:bold;text-align:center}
a{color:#246272}footer{position:absolute;bottom:7mm;right:14mm;font-size:8pt;color:#577178}
"""


def main():
    from matched_route_inputs import build as build_matched_routes
    from archived_matrix import summarize as archive_summary
    from architecture_control import summarize as control_summary
    from stress_components import summarize as stress_summary
    from figure_effects import create as plot_effects

    publish_table()
    archive_summary()
    control_summary()
    stress_summary()
    lock = read(ROOT/"freeze.json")
    profile = read(ROOT/"profile.json")
    gains = {s:{(r["comparison"],r["group"]):r for r in csv_rows(ROOT/"results"/s/"gains.csv")} for s in SPLITS}
    arch_checks = {s:compare_architectures(s, lock["seeds"]) for s in SPLITS}
    # Retain the standalone research figure for reproduction without repeating it in the PDF.
    plot_effects(gains)
    pages = [
        ("Что дали датчики и команды", main_comparison(gains, lock, profile, arch_checks)),
        ("Что даёт каждый вход DeepBlind?", route_comparison(build_matched_routes(lock),lock)),
        ("Как команды влияют на картинку при одних весах?", command_paths(gains)),
        ("Доверие и точность траектории", diagnostics(gains, arch_checks)),
        ("Как выглядит восстановление одного кадра", example_figure(lock["primary"])),
        ("Данные, обучение и проверка", protocol()),
        ("Первичные публикации и материалы эксперимента", materials(gains)),
    ]
    content = []
    for number,(title,body) in enumerate(pages,1):
        content.append(f"<section><header>SharpStep · DeepBlind · Unitree Go2 · эксперимент 5 декабря 2026</header><h1>{title}</h1>{body}<footer>{number}</footer></section>")
    page = ROOT/"report.html"
    page.write_text('<!doctype html><html lang="ru"><meta charset="utf-8"><title>Команды и датчики в DeepBlind на Go2</title><style>'+CSS+'</style><body>'+"".join(content)+'</body></html>')
    EXPORT.parent.mkdir(exist_ok=True,parents=True)
    with tempfile.TemporaryDirectory() as prof, tempfile.TemporaryDirectory(dir=EXPORT.parent) as stage:
        pdf = Path(stage)/"report.pdf"
        subprocess.run(["google-chrome","--headless=new","--disable-gpu","--disable-dev-shm-usage","--no-pdf-header-footer","--user-data-dir="+prof,"--print-to-pdf="+str(pdf),page.as_uri()],check=True)
        pdf.replace(EXPORT)
    dump(ROOT/"headline.json",dict(sensor=gains["fresh"]["matched_C_vs_A","strong"],
         commands=gains["fresh"]["strongest_D_vs_C","strong"],trust=gains["fresh"]["adaptive_vs_constant","strong"],
         replication_sensor=gains["reversal"]["matched_C_vs_A","strong"],replication_command=gains["reversal"]["strongest_D_vs_C","strong"],
         pdf=str(EXPORT),pages=len(pages)))
    print(EXPORT,flush=True)


if __name__ == "__main__":
    main()
