"""Generate the Russian PDF, CSV headline and same-pixel crops from locked outputs."""
import csv
import html
import os
import json
from pathlib import Path
import subprocess
import tempfile
from PIL import Image
import numpy as np
from envrun import ROOT,OLD
from data import read,dump
from summary_stats import save_rows

EXPORT=Path(os.environ.get("SHARPSTEP_REPORT_PATH",ROOT.parents[3]/"exports"/"SharpStep-Go2-DeepBlind-команды-2026-12-05.pdf")).resolve()
ARMS={"A":"Только RGB","B":"RGB и траектория по датчикам","C":"B и сырые показания датчиков","D":"C и управляющие команды"}
ARCH={"spatial":"Пространственная карта","temporal":"Временные энкодеры","trust":"Адаптивное доверие","nominal":"Номинальное движение","inverse":"Фильтрация на трёх глубинах","consistency":"Повторное размытие","no_delta":"Без разности углов"}

def tab(cols,rows):
    return '<table><thead><tr>'+''.join('<th>'+str(s)+'</th>' for s in cols)+'</tr></thead><tbody>'+''.join('<tr>'+''.join('<td>'+str(s)+'</td>' for s in row)+'</tr>' for row in rows)+'</tbody></table>'
def p(s):return '<p>'+s+'</p>'
def fmt(n,d=2,sign=False):
    return (format(float(n),("+" if sign else "")+"."+str(d)+"f")).replace(".",",").replace("-","−")
def band(row,d=2):
    return fmt(row["gain"],d,True)+"% ["+fmt(row["low"],d,True)+"; "+fmt(row["high"],d,True)+"]"
def csvrows(split,name):
    with (ROOT/"results"/split/(name+".csv")).open() as f:return list(csv.DictReader(f))
def finding(r,threshold):
    x,lo,hi=map(lambda k:float(r[k]),("gain","low","high"))
    if lo>threshold:return "нижняя граница интервала выше "+str(threshold)+"%"
    if x>=threshold:return "точечная оценка достигла "+str(threshold)+"%, нижняя граница ниже этого порога"
    if hi<threshold:return "верхняя граница интервала ниже "+str(threshold)+"%"
    return "точечная оценка ниже "+str(threshold)+"%, интервал включает порог"
def interval_verdict(r):
    if float(r["low"])>0:return "снижение ошибки"
    if float(r["high"])<0:return "рост ошибки"
    return "интервал включает ноль"
def geometry(split):
    with (ROOT/"geometry-results"/(split+".csv")).open() as f:rows=list(csv.DictReader(f))
    out={}
    for m in ("feature","nominal"):
        for tag in ("sensors","commands","late","donor","stress"):
            subset=[r for r in rows if r["method"]==m and r["condition"]==tag and r["strong"]=="1"]
            fam=sorted(set(r["family"] for r in subset))
            out[m,tag]=np.sqrt(np.mean([np.mean([float(r["ray_mse_px384"]) for r in subset if r["family"]==k]) for k in fam]))
    return out

def main():
    from publish_results import build as publish_table
    publish_table()
    lock=read(ROOT/"freeze.json");profile=read(ROOT/"profile.json");audit=read(ROOT/"input-audit.json")
    splits=("fresh","reversal")
    gains={k:{(r["comparison"],r["group"]):r for r in csvrows(k,"gains")} for k in splits}
    results={k:{(r["model"],r["condition"],r["group"]):r for r in csvrows(k,"main")} for k in splits}
    full={k:{(r["arm"],r["group"]):r for r in csvrows(k,"full-stream-main")} for k in splits}
    fg={k:{(r["comparison"],r["group"]):r for r in csvrows(k,"full-stream-gains")} for k in splits}
    groups={k:{r["group"]:r for r in csvrows(k,"full-stream-groups")} for k in splits}
    a=lambda label,split="fresh",group="strong":gains[split][label,group]
    prime=lock["primary"]
    pages=[]
    def page(title,body):pages.append('<section><header>SharpStep · Unitree Go2 · 5 декабря 2026</header><h1>'+title+'</h1>'+body+'<footer>'+str(len(pages)+1)+'</footer></section>')
    sensor=a("matched_C_vs_A");command=a("strongest_D_vs_C");gate=a("adaptive_vs_constant")
    command_names={"body":"скорость корпуса","target":"целевые углы суставов","plan":"план поворота"}
    channel_statements=[]
    for k,n in command_names.items():
        r=a("true_vs_no_"+k)
        channel_statements.append(n+" "+fmt(r["gain"],3,True)+"% ("+interval_verdict(r)+")")
    detail="При включении поверх остальных источников на сильных кадрах получены следующие оценки. "+", ".join(channel_statements)+"."
    paths="Через предсказатель траектории команды дали "+band(a("pose_only_vs_off"),3)+", через прямой вход деблюрера "+band(a("direct_only_vs_off"),3)+". На кадрах со скачком заданной угловой скорости вклад команды корпуса составил "+band(a("true_vs_no_body",group="change"),3)+"."
    evidence="В симуляции Go2 на кадрах с сильным движением за выдержку 20 мс относительное снижение MSE от датчиков составило "+band(sensor)+". Дополнительное снижение при использовании команд составило "+band(command)+"."
    page("Что дали датчики и команды",p("Восстановление одного полного RGB-кадра после закрытия затвора. В основной проверке участвовали "+groups["fresh"]["strong"]["frames"]+" кадров с сильным движением из "+groups["fresh"]["strong"]["families"]+" независимых семейств. Все варианты, веса и правила сравнения выбраны на обучении и валидации.")+
         tab(["Вопрос","Относительное снижение MSE, 95% ДИ"],[
             ["Датчики сверх RGB, одинаковая архитектура C",'<b>'+band(sensor)+'</b>'],
             ["Датчики сверх сильнейшего RGB",band(a("strongest_C_vs_A"))],
             ["Команды сверх сильнейшего C",'<b>'+band(command)+'</b>'],
             ["Команды сверх C той же архитектуры D",band(a("matched_D_vs_C"))],
             ["Команды сверх лучшего из B, C и архивных сенсорных вариантов",band(a("D_vs_best_sensor_pipeline"))]])+
         "<h2>Какие команды сработали</h2>"+p(detail+" "+paths)+
         "<h2>Доверие к показаниям</h2>"+p("При штатных датчиках адаптивное взвешивание относительно постоянных весов той же сети дало "+band(gate,4)+". Сравнение отдельно обученных сетей с механизмом и без него дало "+band(a("trust_vs_temporal"))+".")+
         "<h2>Порог 5% и формулировка для статьи</h2>"+p("Датчики — "+finding(sensor,5)+". Команды — "+finding(command,5)+". На дополнительных маршрутах с разворотами датчики дали "+band(a("matched_C_vs_A","reversal"))+", команды — "+band(a("strongest_D_vs_C","reversal"))+".")+p(evidence))
    rows=[]
    for arm in "ABCD":
        r=results["fresh"][prime[arm],"native","strong"];pr=profile[arm]
        effect="—" if arm=="A" else band(a({"B":"strongest_B_vs_A","C":"strongest_C_vs_A","D":"strongest_D_vs_C"}[arm]))
        rows.append([arm,ARCH[lock["selected"][arm]],fmt(r["mse"]),fmt(r["psnr"]),fmt(r["ssim"],4),effect,fmt(pr["total"]/1e6,3),fmt(pr["ms_p50"],1)])
    page("Основное сравнение",tab(["Вход","Надстройка","MSE ↓","PSNR ↑","SSIM ↑","Снижение MSE [95% ДИ]","Млн парам.","мс"],rows)+
         p("У B и C база сравнения — A, у D — C. MSE измерена в квадрате уровней линейного RGB8. PSNR рассчитан в дБ отдельно по кадрам. Каждое семейство имеет одинаковый вес. Время — медиана обработки одного кадра на RTX 5090 от доступных в памяти пакетов и RGB до результата на CPU.")+
         tab(["Вариант","Что доступно модели"],[[k,v] for k,v in ARMS.items()])+
         p("B получает пять оценённых поз за выдержку. C дополнительно получает историю IMU, суставных углов и скоростей, сил контакта и положений стоп. D может использовать команды корпуса, суставные задания и план как при оценке траектории, так и в декодере.")+
         tab(["Добавленный вход","Сильнейшие по валидации","Сопоставимая архитектура"],[[t,band(a("strongest_"+k)),band(a("matched_"+k))] for k,t in (("B_vs_A","Траектория сверх RGB"),("C_vs_B","Сырые датчики сверх траектории"),("C_vs_A","Все датчики сверх RGB"),("D_vs_C","Команды сверх датчиков"))])+
         p("Авторская RGB-основа DeepBlind содержит 31 031 875 параметров. В таблице к параметрам деблюрера добавлены параметры рабочего предсказателя, если он используется. Подробные размеры обеих частей, медиана и 95-й процентиль времени сохранены в profile.json."))
    from figure_effects import create as plot_effects
    plot_effects(gains)
    page("Размер эффекта на сильном движении",'<img style="width:100%" src="'+(ROOT/"results"/"strong-effects.png").as_uri()+'">'+p("Точки показывают относительное снижение MSE, отрезки — 95%-е интервалы по независимым семействам. Ноль соответствует одинаковому качеству изображения. Пунктир отмечает нижний целевой уровень 5%. Траектория и сырые показания сравниваются внутри одной архитектуры. Строка команд сверх датчиков использует сильнейшие D и C по валидации. Нижняя строка включает команды в обоих путях на неизменных весах."))
    for split,title in (("fresh","Обычные маршруты и резкие повороты"),("reversal","Развороты, торможение и смена знака")):
        rows=[]
        for g,ru in (("strong","Сильное движение"),("all","Весь поток"),("quiet","Спокойные кадры"),("change","Смена команды"),("startup","Первые восемь кадров")):
            n=groups[split][g]
            rows.append([ru,n["frames"],n["routes"]+" / "+n["families"],*[fmt(full[split][arm,g]["mse"]) for arm in "ABCD"],band(fg[split]["D_vs_C",g])])
        rows2=[[ru,band(fg[split]["C_vs_A",g]),band(fg[split]["D_vs_C",g])] for g,ru in (("strong","Сильное движение"),("all","Весь поток"),("quiet","Спокойные кадры"),("change","Смена команды"))]
        body=p("Проверка "+("на первичной независимой выборке." if split=="fresh" else "на второй независимой выборке с теми же зафиксированными весами.")+" Две ветви каждого семейства используют общие начальные условия и сцену. В колонке «маршруты / семейства» первая величина считает отдельные записи, вторая — независимые блоки.")+tab(["Группа","Кадры","Маршруты / семейства","A","B","C","D","D против C [95% ДИ]"],rows)+tab(["Группа","Датчики сверх RGB [95% ДИ]","Команды сверх датчиков [95% ДИ]"],rows2)
        body+=p("Сильное движение означает средний путь проекций ≥ 4,37 пикселя по 63 лучам на глубине 1 м при ширине изображения 384. Смена команды означает скачок доставленной заданной угловой скорости ≥ 0,10 рад/с по модулю за последние 100 мс. Группы могут пересекаться.")
        if split=="reversal":body+=p("Два стандартных сброса IsaacLab при контакте корпуса прервали первые попытки. Те же маршруты записаны целиком с физикой контакта. Для обеих ветвей двух семейств пол оптической сцены опущен на 0,168 и 0,190 м. Взяты все кадры с падениями и последующим движением.")
        else:body+=p("В поток включены все 150 кадров каждой записи. В первые восемь кадров недостающая история заполняется обучающим средним и давней временной меткой. В этой части не встретилось кадров выше порога сильного движения.")
        page(title,body)
    body=p("Один и тот же обученный D обрабатывает один и тот же RGB при включении разных путей. Обучение допускало пропуск целой командной ветви или отдельных источников. Положительное число означает, что верные команды уменьшили ошибку.")
    body+=tab(["Что включили относительно полностью выключенных команд","Осн. выборка, сильные","Развороты, сильные"],[[n,band(a(k),3),band(a(k,"reversal"),3)] for k,n in (("pose_only_vs_off","Только путь через траекторию"),("direct_only_vs_off","Только прямой вход"),("true_vs_both_off","Оба пути вместе"))])
    body+=tab(["Источник, основная выборка","Только через траекторию","Только прямо","Оба пути, только этот источник","Сверх прочих команд"],[[n,band(a(k+"_pose_vs_off"),3),band(a(k+"_direct_vs_off"),3),band(a(k+"_vs_off"),3),band(a("true_vs_no_"+k),3)] for k,n in command_names.items()])
    body+=tab(["Корректные данные относительно вмешательства","Сильные","Резкая смена команды"],[[n,band(a(k),3),band(a(k,group="change"),3)] for k,n in (("true_vs_late","Тот же пакет плана с опозданием на 250 мс"),("true_vs_donor","Чужая история сходной амплитуды"),("plan_vs_donor_plan","Чужой план, остальные команды отключены"))])
    body+=p("Донор взят из другого семейства при том же типе маршрута; для поворота выбран противоположный знак с близким модулем. Сопоставляются одинаковые моменты записи. Задержка меняет только доставку пакета наблюдателю. Отдельные эффекты могут взаимодействовать и не обязаны складываться.")
    page("Какой путь использовала команда",body)
    body=p("Правильный источник включается поверх двух других при фиксированных весах. В одинаковые тестовые кадры подаются те же RGB и датчики. В таблице приведены номинальные 95%-е интервалы для каждой группы отдельно.")
    for split,title in (("fresh","Основной тест"),("reversal","Развороты и торможение")):
        body+="<h2>"+title+"</h2>"+tab(["Команда","Сильное движение","Спокойные кадры","Скачок заданной скорости"],[[n,*[band(a("true_vs_no_"+k,split,g),3) for g in ("strong","quiet","change")]] for k,n in command_names.items()])
    with (ROOT/"results"/"signal-coverage.csv").open() as f:
        coverage={r["split"]:r for r in csv.DictReader(f) if r["group"]=="strong"}
    body+=tab(["Только сильное движение со скачком команды","Кадры","Все команды на одних весах","D против C"],[[title,coverage[split]["changed_yaw"],band(a("true_vs_both_off",split,"strong_change"),3),band(a("strongest_D_vs_C",split,"strong_change"))] for split,title in (("fresh","Основной тест"),("reversal","Развороты"))])
    body+=p("В основном тесте действующий ненулевой план поворота присутствовал в "+coverage["fresh"]["nonzero_visible_yaw"]+" из "+coverage["fresh"]["frames"]+" сильных кадров. Медианный возраст последнего измерения IMU при закрытии затвора составил "+fmt(coverage["fresh"]["imu_age_ms_median"],2)+" мс. В обучающей части ненулевой действующий план наблюдался в "+coverage["train"]["nonzero_visible_yaw"]+" из "+coverage["train"]["frames"]+" сильных кадров.")
    body+=p("Второй набор включает более жёсткие манёвры. Его результаты получены после замораживания выбора на той же версии модели, отдельно от основной оценки. Различие между подгруппами само по себе ещё требует проверки взаимодействия.")
    page("Команды в разных режимах движения",body)
    body=p("Все строки показывают относительное снижение MSE на сильном движении. Испытания с задержкой, потерями и шумом выделены отдельно от штатной работы.")
    body+=tab(["Сравнение","Основная выборка","Развороты"],[[n,band(a(k),4 if k=="adaptive_vs_constant" else 3),band(a(k,"reversal"),4 if k=="adaptive_vs_constant" else 3)] for k,n in (("C_right_vs_foreign_sensors","Согласованные сенсоры против чужих, одни веса C"),("B_right_vs_foreign_sensors","Своя траектория против траектории донора, одни веса B"),("trust_vs_temporal","Сеть с доверием против временной сети"),("adaptive_vs_constant","Обученное доверие против постоянного, одни веса"),("stress_trust_vs_temporal","Сеть с доверием, ухудшенные измерения"),("stress_adaptive_vs_constant","Доверие против постоянного, ухудшенные измерения"),("nominal_vs_feature","Номинальное движение против команды-признака"),("joint_discrepancy","Явная разность заданных и измеренных углов"),("oracle_vs_sensor","Истинные позы вместо прогноза, временная сеть"),("inverse_oracle_vs_sensor","Истинные позы вместо прогноза, три глубины"),("consistency_oracle_vs_sensor","Истинные позы вместо прогноза, повторное размытие"))])
    body+=p("В строках с донором RGB и веса сохранены, а телеметрия заменена чужой. Это проверяет чувствительность к правильным показаниям. Целевой выигрыш от добавления датчиков измеряется относительно работающего RGB-контроля A.")
    body+=p("Для диагностических строк с истинной траекторией сеть отдельно обучена на истинных позах. Сравнение использует B и ту же архитектуру с оценкой по датчикам. Адаптивное доверие заменяли на средние веса, вычисленные на сильных валидационных кадрах, с сохранением остальных параметров. В стресс-тесте задержки IMU и проприоцепции увеличены на 20 и 30 мс, каждый четвёртый пакет удалён, к IMU добавлен шум.")
    geo=geometry("fresh")
    body+=tab(["Предсказатель","Датчики","Датчики и команды","Поздний план","Чужие команды","Стресс"],[[n,*[fmt(geo[k,tag],3) for tag in ("sensors","commands","late","donor","stress")]] for k,n in (("feature","Команда-признак"),("nominal","Номинальное движение"))])
    body+=p("В нижней таблице приведена среднеквадратичная ошибка проекции пяти поз относительно симулятора в пикселях при ширине 384. К закрытию затвора фактические измерения уже дают ошибку "+fmt(geo["feature","sensors"],3)+" пикселя. С командами она составляет "+fmt(geo["feature","commands"],3)+". Даже обучение на точных позах дало в варианте с повторным размытием лишь "+band(a("consistency_oracle_vs_sensor"),3)+" по MSE изображения. Глубина объектов и детали, потерянные при смазе, остаются неизвестными.")
    page("Доверие и точность траектории",body)
    from stress_components import summarize as summarize_stress
    summarize_stress()
    with (ROOT/"results"/"stress-components.csv").open() as f:
        stress={(r["split"],r["perturbation"],r["comparison"]):r for r in csv.DictReader(f)}
    body=p("Для этой дополнительной диагностики модель и порог сильного движения зафиксированы. В каждом опыте изменён один фактор доставки или измерения. Командные пакеты, камера и физическое движение совпадают. Основные сравнения проводились при штатных датчиках.")
    for split,name in (("fresh","Обычные маршруты"),("reversal","Развороты")):
        body+="<h2>"+name+"</h2>"+tab(["Вмешательство","Адаптивные коэффициенты против постоянных","Сеть с доверием против сети без него","С ухудшением против штатной работы"],[[label,*[band(stress[split,key,c],3) for c in ("adaptive_vs_constant","trust_vs_temporal","perturbed_vs_nominal")]] for key,label in (("delay","Только задержка"),("loss","Только пропуски"),("noise","Только шум"))])
    body+=p("Задержаны только измерения IMU и суставов на 20 и 30 мс соответственно. В проверке потерь удалён каждый четвёртый пакет обеих групп. В проверке шума стандартные отклонения составляют 0,04 рад/с и 0,25 м/с². Раздельные вмешательства добавлены как диагностические после запуска основного теста. Доверительные интервалы не корректировались за множественные сравнения.")
    page("Задержка, потери и шум по отдельности",body)
    page("Как устроена надстройка DeepBlind",
         p("К закрытию затвора доступны весь смазанный RGB и уже доставленные измерения. Предсказатель начинает с интеграла гироскопа и оценивает поправку к пяти позам камеры за 20 мс. В командном варианте можно задать номинальное перемещение интегрированием выданной скорости корпуса. Истории измерений и команд охватывают десять точек за последние 200 мс. Для обучающих кадров предсказания получены с исключением целых семейств по трём блокам.")+
         tab(["Изменение","Как оно влияет на изображение"],[
             ["Пространственная карта","В два последних масштаба декодера передаются 8 последовательных векторов смещения. Декодер выбирает признаки на концах предполагаемого следа; дополнительную пространственную поправку оценивает по самому RGB."],
             ["Порядок пакетов","Две отдельные временные свёрточные сети кодируют датчики и команды с возрастами пакетов. В отдельном сравнении добавлены 12 разностей между заданными и измеренными суставными углами."],
             ["Доверие","Два коэффициента от 0 до 1 масштабируют сенсорный и командный коды. Они вычисляются по обоим кодам и четырём возрастам последних наблюдений; визуальная ветвь работает в каждом варианте."],
             ["Три глубины","На глубинах 0,6, 1,5 и 4 м строятся три гипотезы проекции. Локальный фильтр Винера даёт поправку к RGB для каждой глубины, а сеть по изображению учится их смешивать."],
             ["Повторное размытие","Сеть оценивает по RGB уточнение направления и кривизну следа. Предварительный резкий результат снова размывается по этому следу. Разность между полученным и наблюдаемым кадром участвует в уточнении резкого RGB."]
         ])+
         p("В A подаётся тождественная геометрия, временные коды получают нейтральные входы. В варианте с повторным размытием A также может сама оценивать след по изображению. У B и C командные пути выключены. При проверке каналов D независимо меняют доступность команды в предсказателе и в декодере. Основная CNN и её авторские начальные веса общие для всех опытов."))
    entries=[]
    for arch in ("spatial","temporal","trust","nominal","no_delta","inverse","consistency","oracle","inverse_oracle","consistency_oracle"):
        vals=[]
        for arm in "ABCD":
            files=sorted((ROOT/"fits").glob(f"{arch}-{arm}-*/done.json"))
            vals.append(fmt(np.mean([read(f)["val"] for f in files]))+" ("+str(len(files))+")" if files else "—")
        entries.append([ARCH.get(arch,arch),*vals])
    body=p("Ячейка показывает среднюю по запускам MSE на сильной валидационной выборке. В скобках указано число начальных seed. Проверены 6 976 обучающих кадров и 288 валидационных кадров из раздельных маршрутов; сильных среди них 1 394 и 87 соответственно.")+tab(["Надстройка","A","B","C","D"],entries)
    body+=p("Все новые модели начаты с одних авторских весов. На каждый запуск приходится 840 обновлений по четыре фрагмента 96×96. В первых 120 обновлениях основа заморожена. Шаг AdamW для надстройки первоначально 0,0005, для основы 0,000015. На каждом seed совпадают изображения, координаты фрагментов и число шагов у сопоставимых вариантов.")
    hist=read(ROOT/"historical"/"strong-validation.json")["mse"]
    body+=tab(["Сохранённая версия","Её MSE на сильной валидации","Новая против старой, сильный независимый тест"],[[arm,fmt(hist[f"blind-a{i}-w16"]),band(a("new_"+arm+"_vs_old_"+arm))] for i,arm in enumerate("ABCD",1)])
    body+=p("Строка A последней таблицы измеряет эффект изменения архитектуры и режима дообучения при тех же RGB-входах. Сопоставление C−A и D−C внутри одной новой архитектуры приведено отдельно. Исходные веса и архивные результаты сохранены.")
    page("Поиск архитектуры и архивные модели",body)
    from architecture_control import summarize as summarize_arch
    summarize_arch()
    with (ROOT/"architecture-control"/"gains.csv").open() as f:control=list(csv.DictReader(f))
    body=p("Пользу нового способа обработки изображения можно измерить на одном лишь RGB. Прежняя надстройка DeepBlind повторно обучена с теми же авторскими весами, последовательностями фрагментов, оптимизатором, числом шагов и тремя seed, что и новый A. В обеих колонках индексация сильного движения совпадает.")
    body+=tab(["Сравнение на одном RGB","Выборка","MSE новой","MSE базы","Снижение MSE [95% ДИ]"],[["Новая A против "+("прежней надстройки" if r["reference"]=="oldrgb-A" else "временной надстройки"),"Основная" if r["split"]=="fresh" else "Развороты",fmt(r["mse_new"]),fmt(r["mse_ref"]),band(r)] for r in control])
    body+=p("Контроль с повторно обученной прежней архитектурой добавлен после начала расчёта первичного теста и до просмотра его сравнений. Для него заранее зафиксирована дополнительная проверка на ещё не открытых маршрутах с разворотами. Веса основных A–D и цели исходной проверки сохранены. Сравнение с временной надстройкой использует модели из исходного списка.")
    old_params=read(ROOT/"fits"/"oldrgb-A-642501"/"done.json")["parameters"]
    body+=p("Новый вариант A содержит "+f'{profile["A"]["total"]:,}'.replace(","," ")+" параметров. У прежней повторно обученной RGB-версии их "+f'{old_params:,}'.replace(","," ")+".")
    body+=p("Изменения MSE между этими RGB-версиями относятся к архитектуре при заданном бюджете. Вклад верных показаний исследуется отдельными контрастами C/A и D/C и подстановкой чужих записей на одних весах. В последнем случае изменяются только поданные значения.")
    page("Архитектура при одном и том же RGB",body)

    from archived_matrix import summarize as summarize_archive
    summarize_archive()
    with (ROOT/"results"/"archived-comparison.csv").open() as f:
        archived={(r["split"],r["model"]):r for r in csv.DictReader(f)}
    lineup=read(OLD/"selection.json")["main"]
    winners=[]
    for name in lineup:
        row=[name]
        for split in ("fresh","reversal"):
            r=archived[split,name]
            row.extend([fmt(r["mse"]),band({"gain":r["best_gain"],"low":r["best_low"],"high":r["best_high"]})])
        winners.append(row)
    best_slot=next(iter(archived.values()))["best_new_arm"]
    page("Все 14 вариантов прежнего отчёта",p("Каждая архивная строка повторно оценена на тех же сильных кадрах, что и новые модели. В столбцах выигрыша указано снижение MSE новой версии "+best_slot+", выбранной по валидации среди A–D, относительно соответствующей архивной строки. Для новых весов усреднены три seed.")+
        tab(["Архивная модель","MSE, основной тест","Новая против архивной [95% ДИ]","MSE, развороты","Новая против архивной [95% ДИ]"],winners)+p("В results/archived-comparison.csv приведены также PSNR, SSIM и сравнение каждой строки с полным новым вариантом D. Архивные номера a1, a2, a3 и a4 соответствуют входам RGB, RGB с траекторией, добавлению сырых измерений и добавлению команд."))
    examples=sorted((ROOT/"examples").glob("*/frame.json"))
    for z in examples:
        info=read(z);dest=z.parent;ims=[]
        for key,title in (("raw","Смазанный RGB"),("sharp","Резкий эталон"),*((k,k+" · "+ARMS[k]) for k in "ABCD")):
            raw=Image.open(dest/(key+".png"))
            crop=dest/(key+"-crop.png");raw.crop((136,64,248,152)).save(crop)
            ims.append('<figure><img src="'+html.escape(crop.as_uri())+'"><figcaption>'+title+'</figcaption></figure>')
        page("Один фрагмент для всех вариантов",p("Маршрут "+info["key"]+", кадр "+str(info["frame"])+", путь проекции "+fmt(info["strength"])+" пикс. В каждом из первых трёх семейств показан центральный фрагмент наиболее подвижного кадра поворотной ветви. Выбор сделан по геометрии.")+'<div class="grid">'+''.join(ims)+'</div>'+p("Окно 112×88 пикселей показано с одинаковым увеличением. Полные исходные и восстановленные изображения находятся в examples/"+dest.name+"."))
    body=p("Для парного интервала сначала вычисляется средняя MSE кадров внутри каждого независимого семейства и усредняются три запуска модели. Затем с возвращением выбираются семейства — 20 000 выборок. В каждом повторе заново вычисляется 100 × (1 − MSE новой модели / MSE базы). Границы интервала соответствуют процентилям 2,5 и 97,5. Отрицательный знак означает рост ошибки. Два маршрута одного старта остаются в одном блоке.")
    body+=p("Интервалы характеризуют вариацию семейств при фиксированных обученных весах. Три seed меняют инициализацию и порядок обучения деблюрера. Для каждого способа оценки траектории предсказатель общий. Разброс между запусками приведён отдельно. Ансамблирование изображений не применялось. Многочисленные проверки каналов и подгрупп имеют номинальные интервалы без поправки на множественность. Маршруты, сцены и оптика получены в одной симуляции и с одним контроллером Go2. Для переноса на физическую камеру требуется отдельный эксперимент.")
    seed_data=csvrows("fresh","gains-by-seed")
    body+=tab(["Сравнение","642501","642502","642503"],[[n,*[fmt(next(r["gain"] for r in seed_data if r["comparison"]==k and r["group"]=="strong" and r["seed"]==str(seed)),2,True)+"%" for seed in lock["seeds"]]] for k,n in (("matched_C_vs_A","Датчики сверх RGB"),("strongest_D_vs_C","Команды сверх лучшего C"))])
    body+=p("Истинные позы используются для силы движения, обучения предсказателя и отдельно обозначенных диагностических строк. Префиксы доставленных измерений для каждого кадра воспроизведены из исходных логов. Максимальные расхождения с входными массивами по IMU, командам и гироскопическому движению равны нулю.")
    if (ROOT/"single-frame-replay.json").exists():
        check=read(ROOT/"single-frame-replay.json")
        body+=p("Отдельный вызов deploy.py для кадра 124 совпал с пакетным расчётом за исключением "+str(check["differing_values"])+" из "+str(check["rgb_values"])+" значений RGB. Максимальная разница составила один уровень RGB8. Время в таблице измерено для одиночного вызова.")
    body+=p("Файлы freeze.json и protocol.txt фиксируют версии и процедуру. README.md содержит команды воспроизведения. В scores/ и cold-scores/ сохранены покадровые значения; в results/ — покадрово проверенные агрегаты, интервалы и результаты по seed. Полные результаты промежуточного поиска и причин перехода к новым вариантам находятся в fits/ и experiment_log.txt.")
    page("Как воспроизвести и интерпретировать",body)
    body=""
    for block in (ROOT/"literature.txt").read_text().strip().split("\n\n"):
        if block.startswith("На шагающих роботах"):
            page("Первичные публикации",body);body=""
        ls=block.splitlines();body+=p(html.escape(ls[0]))
        if len(ls)>1:body+='<div class="refs">'+' · '.join('<a href="'+html.escape(u)+'">'+html.escape(u.split("//")[-1].split("/")[0])+'</a>' for u in ls[1:])+'</div>'
    page("Деблюр на роботах и роль команд",body)
    css='''@page{size:A4;margin:0}*{box-sizing:border-box}body{margin:0;color:#182b33;font:10.1pt/1.39 "DejaVu Sans",sans-serif}section{width:210mm;min-height:296mm;padding:13mm 14mm 16mm;position:relative;break-after:page}section:last-child{break-after:auto}header{font-size:8pt;letter-spacing:.6px;color:#326c78;border-bottom:1px solid #9db8bc;padding-bottom:3mm}h1{font-size:20pt;line-height:1.12;margin:7mm 0 5mm}h2{font-size:13pt;margin:5mm 0 1.5mm}p{margin:2.5mm 0 3mm}table{border-collapse:collapse;width:100%;margin:4mm 0;font-size:8.1pt;line-height:1.28}th,td{text-align:left;vertical-align:top;padding:1.8mm 1.2mm;border-bottom:1px solid #d5dfe0}th{background:#e2edef;color:#184751}footer{position:absolute;bottom:7mm;right:14mm;color:#577178;font-size:8pt}.grid{display:grid;grid-template-columns:1fr 1fr;gap:3mm 5mm}.grid figure{margin:0}.grid img{height:45mm;width:100%;object-fit:contain;background:#263137;image-rendering:pixelated}.grid figcaption{font-size:8pt}.refs{font-size:8.5pt;margin-top:-1.6mm;color:#286979}a{color:inherit}'''
    path=ROOT/"report.html"
    path.write_text('<!doctype html><html lang="ru"><meta charset="utf-8"><title>Команды и датчики в DeepBlind на Go2</title><style>'+css+'</style><body>'+''.join(pages)+'</body></html>')
    EXPORT.parent.mkdir(exist_ok=True,parents=True)
    with tempfile.TemporaryDirectory() as prof:
        subprocess.run(["google-chrome","--headless=new","--disable-gpu","--disable-dev-shm-usage","--no-pdf-header-footer","--user-data-dir="+prof,"--print-to-pdf="+str(EXPORT),path.as_uri()],check=True)
    dump(ROOT/"headline.json",dict(sensor=sensor,commands=command,trust=gate,replication_sensor=a("matched_C_vs_A","reversal"),replication_command=a("strongest_D_vs_C","reversal"),pdf=str(EXPORT),pages=len(pages)))
    print(EXPORT,flush=True)
if __name__=="__main__":main()
