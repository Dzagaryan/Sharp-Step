"""Reader-facing confirmatory report, created from the verified physical measurements."""
import json
from pathlib import Path
ROOT=Path(__file__).resolve().parent
def read(file):return json.loads((ROOT/file).read_text())
d=read("design.json");x=read("confirmation.json");r=read("results.json");cal=read("doses.json")
names={"R8x":"GS8 RAW","CX8x":"GS8 + точный C"};groups=r["groups"]
def f(v,n=3):return "∞ / нет оценки" if v is None else f"{v:.{n}f}".replace(".",",")
def ok(v):return "да" if v else "нет"
def table(head,rows):return ["","| "+" | ".join(head)+" |","|"+"|".join(["---"]*len(head))+"|",*["| "+" | ".join(map(str,row))+" |" for row in rows]]
def interval(arr,n=3):return "…".join(f(v,n) for v in arr)
L=["# Независимая проверка GS8+C на 12 новых состояниях Go2","",
    f"**Совокупная инженерная приёмка {'пройдена' if x['passes']['engineering'] else 'не пройдена'}.** "
    f"Одновременные критерии по PSNR и задержке — {ok(x['passes']['statistical'])}. Все операционные условия — {ok(x['passes']['operational'])}. "
    f"Геометрическая проверка 144 доз — {ok(x['passes']['dose_geometry'])}. Ориентир +0,5 дБ по всем четырём нижним границам — {ok(x['passes']['quality_target'])}.",
    "", "Новые независимые стартовые состояния Unitree Go2 на плоском полу: 6 левых и 6 правых поворотов, скорости 0,34/0,42/0,50/0,58 м/с по 3 состояния и все 12 фаз появления светового сигнала за период кадра. "
    "Каждый старт проходит STOP и GO дважды — с GS8 RAW и GS8+C. Камера 384×216 при 30 Гц и экспозиции 8 мс; 200 Гц физики, 50 Гц настоящий актор, 24 подвыборки света и моделируемый шум. "
    "Обе камеры рассчитывают исходную PRE. C дополнительно исполняет фильтр Photon5 и восстановление цвета с точной исходной яркостью до передачи полного RGB детектору и приводу.",
    "","## Формальные границы",
    "","Единица независимости — полный старт. 20 000 парных кластерных выборок по 12 состояниям. Восемь односторонних требований получают по 0,00625 ошибки "
    "при семейном уровне 5%. В таблице также даны двусторонние маргинальные 95% интервалы. P95 считается по всем 1 224 назначенным кадрам материала на камеру. Для PSNR сначала усредняются 102 кадра каждого собственного движения, затем 12 равновесных состояний."]
rows=[]
for kind in ("stop","go"):
    v=x["inference"][kind]
    for k,label,threshold in (("full_db","ΔPSNR полный, дБ",">0"),("crop_db","ΔPSNR crop8, дБ",">0"),("motor_p95_loss_ms","Потеря p95 C к RAW, мс","≤1"),("motor_p95_candidate_ms","Абсолютный p95 C, мс","≤33,333")):
        a=v[k];rows.append([kind.upper(),label,f(a["estimate"]),interval(a["ci95"]),"нижняя" if a["one_sided"]=="lower" else "верхняя",f(a["simultaneous_bound"]),threshold,ok(a["passes"]),ok(a["target_pass"]) if "target_pass" in a else "—"])
L+=table(["Материал","Величина","Оценка","95% интервал","Граница","Одновременная граница","Порог","Прошёл","Цель ≥0,5 дБ"],rows)
rows=[]
for kind in ("stop","go"):
    a=x["inference"][kind]
    for k in ("full_db","crop_db"):
        t=a[k];rows.append([kind.upper(),k,f(t["estimate"]),f(t["mean_gain_own_raw"]),f(t["mean_gain_common_scene"]),f'{t["improved_routes"]}/12'])
L+=["","Первый контраст ниже включает последствия иной реакции и траектории собственного контроллера. Второй сравнивает цифровой выход со своим же шумным RGB. Третий ограничен кадрами общего физического префикса, усреднение везде по маршрутам."]+table(["Материал","Канал","Отдельно исполненные камеры, дБ","Свой RAW у C, дБ","Только общие физические кадры, дБ","Стартов с улучшением"],rows)
L+=["","## Инвариант яркости, движение и качество",
    "",f"Независимо полученное изображение исходной реализации C совпало с каждым из {x['identity']['candidate_replayed_rgb_bytes']:,} байт RGB кандидата. "
    f"Грейскейл C совпал с собственным RAW на всех {x['identity']['candidate_gray_bytes']:,} байтах {x['identity']['candidate_gray_frames']} кадров. "
    "Обе проверки используют действительно исполненную экспозицию и фактически доставленный RGB. Резкие эталоны были восстановлены по физической позе и текущему материалу каждого кадра."]
rows=[]
for kind in ("stop","go"):
    for arm,name in names.items():
        a=groups[kind][arm];v=a["video"];q=v["quality"]["available"]
        rows.append([kind.upper(),name,f(q["full_db"]),f(q["crop_db"]),f(q["epe"],6),f(100*q["retention"],2) if q["retention"] is not None else "—",
            f'{v["supported_windows"]}/{v["windows"]}',v["endpoint_observations"],v["eligible_tail"],f(a["common"]["p95"]),f(v["observed_age_p95_ms"])])
L+=table(["Материал","Камера","Полный дБ","Crop8 дБ","EPE, px192","Удержание, %","Окна с опорой","Конечные опоры","Опоры хвоста","Общий p95, мс","Наблюдаемый центр → привод"],rows)
for kind in ("stop","go"):
    v=r["comparisons"][kind]["R8x/CX8x"];b=v["video"]
    L+=["",f"**{kind.upper()}**. Общих физических кадров {b['shared_decision_frames']}, решений детектора, изменившихся в них, {b['different_decisions']}. "
        f"В {b['shared_windows']} общих неперекрывающихся окнах {b['shared_endpoints']} конечных наблюдений, выигрыш EPE {f(b['shared_gain_epe'],6)} px192. "
        f"Кандидат получил привод раньше / в том же такте / позже / без пары для {v['earlier']}/{v['same']}/{v['later']}/{v['unpaired']} кадров. "
        f"Число траекторий с различным по времени действием — {len(b['physical_input_forks'])}."]
L+=["","## Часы и поведение при сигнале","",
    "Физический бюджет торможения определялся 12 реальными дозами каждого состояния, от немедленной записи до задержек 20…200 мс и отдельного пропуска тормоза. "
    "Для успешного STOP требуется действительный моторный двойник и лишний путь не более +5 см к немедленному ответу. Доля физических успехов указана с точным 95% биномиальным интервалом на 12 стартах. "
    "Часы учитывают запуск, долги и период: RTF ≥0,98, FPS ≥29,4, p95 долга ≤10 мс, конец ≤20 мс, p95 периода ≤45 мс и 102 квитанции."]
rows=[]
for kind in ("stop","go"):
    for arm,name in names.items():
        u=x["operational"][arm+"/"+kind];g=groups[kind][arm];v=g["video"];st=g["stages"]
        rows.append([kind.upper(),name,f'{u["physical"]}/12',interval([100*i for i in u["physical_ci95"]],1),
             f'{u["pace"]}/12',f'{u["no_false_stop"]}/12',f(v["fps"][0],2)+"…"+f(v["fps"][1],2),
             f(st["raw_to_output"]["p95"]),f(st["final_to_publish"]["p95"]),f(st["close_to_publish"]["p95"]),
             f'{g["in_period"]}/1224',v["extra_shared_slot"],v["missing"]])
L+=table(["Материал","Камера","Успех движения","95% успеха, %","Допуск времени","Без ложного STOP","FPS","POST p95, мс","Поза → выдача","Закрытие → выдача","За период","Доп. RGB в общем такте","Без ACK"],rows)
exceptions=[]
for k,g in x["operational"].items():
    for v in g["pace_exceptions"]:
        exceptions.append(k+" "+v["route"]+" ("+", ".join(x for x,good in v["checks"].items() if not good)+f", p95 {f(v['debt_p95_ms'])} мс, конец {f(v['terminal_ms'])} мс)")
    for name in g["outcome_exceptions"]:exceptions.append(k+" "+name+" — физический критерий")
L+=["",("Зарегистрированные отказы: "+", ".join(exceptions)+".") if exceptions else "Все зарегистрированные операционные условия соблюдены.",
    "","## По каждому старту","",
    "Потеря — разность p95 кандидата и RAW в пределах конкретного старта. Такты STOP даны фактическими записями привода на сетке 50 Гц. Колонка про лишний путь использует физические двойники обеих систем."]
rows=[]
for route,branch in d["assignments"]:
    clip=next(c for c in d["clips"] if c["clip_id"]==route);s=x["route"][route]["stop"];go=x["route"][route]["go"]
    ru=r["routes"][route]["arms"];a,b=[ru[k+"/stop"] for k in d["arms"]];me=cal[route]
    rows.append([route[-2:],branch,f(clip["speed"],2),f(clip["cue_offset_from_zero_phase_ms"],2),
        f(s["psnr_gain_db"]["full_db"]),f(go["psnr_gain_db"]["full_db"]),f(s["motor_p95_loss_ms"]),f(go["motor_p95_loss_ms"]),
        "/".join("пропуск" if t is None else str(t) for t in s["brake_ticks"]),a["last_safe"],
        f(a["extra_cm"],2)+"/"+f(b["extra_cm"],2),f(me[-1]["additional_cm"],2)])
L+=table(["Старт","Поворот","м/с","Фаза, мс","ΔдБ STOP","ΔдБ GO","Потеря p95 STOP","Потеря p95 GO","Тормоз RAW/C","Последний безопасный","Лишний путь RAW/C, см","Пропуск тормоза, доп. см"],rows)
cnt=r["counts"]
L+=["","## Воспроизводимость и границы интерпретации","",
   f"Скорирование включает {cnt['streams']} потоков, {cnt['frames']} кадров, {cnt['acks']} собственных моторных квитанций, {cnt['samples']} подвыборок "
   f"света, {cnt['post']} цифровых результатов, {cnt['actor']} фактически записанных 12D действий и {cnt['calibrators']} отдельно выполненных физических вмешательств. "
   f"Полное совпадение движения и двигательных выходов с соответствующей дозой у {cnt['twins']}/{cnt['streams']} потоков. Две группы процессорных ядер независимо восстановили "
   "каждый архивный кадр и повторили расчёт всех доверительных границ. Пропуск кадра учитывается как бесконечный возраст. В пустых геометрических окнах EPE не определяется.",
   "","Это проверка вторичной инженерной гипотезы фиксированной камеры на данной модели освещения и станции. Двенадцать независимых стартов дают ограниченную точность для редких отказов. "
   "Команды управления в сравнении не меняются; результат относится к цифровой обработке изображений.",
   "","[Протокол до запуска](REGISTRATION.md) · [Новые исходные состояния и назначения](design.json) · [Оценки и доверительные границы](confirmation.json) · [Все метрики](results.json) · [144 нативные дозы](doses.json) · [Воспроизведение](reproduce.sh)"]
(ROOT/"README.md").write_text("\n".join(L)+"\n")
