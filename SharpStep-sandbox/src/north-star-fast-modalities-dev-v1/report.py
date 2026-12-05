import json
from pathlib import Path
root=Path(__file__).resolve().parent
r=json.loads((root/"results.json").read_text())
g=r["groups"];cnt=r["counts"]
name={"Sx":"S · измерения","Bx":"B · выданная скорость","BPx":"BP · скорость и пакет плана","FPx":"FP · все входы и план"}
def f(v,n=3):return "—" if v is None else f"{v:.{n}f}".replace(".",",")
lines=["# Только выданные команды против сенсоров на быстрой камере","",
       "Два знакомых состояния Go2 02 и 04, по одному положительному STOP и зелёному GO для каждой из четырёх сборок. "
       "На всех сборках камера 384×216, 30 Гц, с центром −6 мс, быстрым полосовым интегрированием 24 отсчётов, тем же физическим шумом и Photon columns_exact. "
       "Кадр прослежен до фактической записи приводов на 50 Гц. 95-й процентиль посчитан по всем 204 запланированным кадрам STOP каждой сборки.",
       "","| Сборка | Общий центр → привод p95, мс | Свой центр → привод p95, мс | Последний отсчёт → выдача p95, мс | Закрытие → выдача p95, мс | Выданы в 6 мс от последнего отсчёта | За 33,33 мс до привода от общего центра | Вовремя STOP | Ложные GO |",
       "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
for arm,label in name.items():
    s=g[arm]["stop"];go=g[arm]["go"]
    lines.append(f"| {label} | {f(s['p95']['common'])} | {f(s['p95']['center'])} | {f(s['stages']['final_to_publish']['p95'])} | "
                 f"{f(s['stages']['close_to_publish']['p95'])} | {s['within6']}/{s['assigned']} | {s['in_period_common']}/{s['assigned']} | {s['timely']}/2 | {go['false_cases']}/2 |")
lines+=["","| С исходной на целевую сборку | Выигрыш p95 STOP / GO, мс | Выигрыш EPE, px192 | Изменение удержания, п.п. | Полный PSNR, дБ | PSNR crop8, дБ | Ранний / тот же / поздний / пропущенный такт по frame_id на STOP |",
        "|---|---:|---:|---:|---:|---:|---:|"]
for ref,test in r["comparisons"]:
    a,b=g[ref]["stop"],g[test]["stop"];qa,qb=a["quality"]["available"],b["quality"]["available"]
    delta=lambda k: g[ref][k]["p95"]["common"]-g[test][k]["p95"]["common"]
    counts=[sum(len(rr["slots"][f"{ref}-{test}/stop"][k]) for rr in r["routes"].values()) for k in ("earlier","same","later","unpaired")]
    loss=None if qa["epe"] is None or qb["epe"] is None else qa["epe"]-qb["epe"]
    rt=None if qa["retention"] is None or qb["retention"] is None else 100*(qb["retention"]-qa["retention"])
    lines.append(f"| {ref[:-1]} → {test[:-1]} | {f(delta('stop'))} / {f(delta('go'))} | {f(loss,5)} | {f(rt,2)} | "
                 f"{f(qb['full_db']-qa['full_db'])} | {f(qb['crop_db']-qa['crop_db'])} | {' / '.join(map(str,counts))} |")
lines+=["","Положительная разность означает выигрыш целевой сборки. Оптическая точность и удержание рассчитаны по исходным ближним точкам общего окна f36…47 "
        "на маршрутах, где они наблюдаемы. Обе PSNR включают оба движения. Порог исходной цели — выигрыш ≥5 мс к быстрейшему подходящему сенсорному методу при заданном качестве и соблюдении индивидуальных физических сроков. "
        "Два разработочных состояния дают направление для нового эксперимента. Для оценки переноса они дают две независимые единицы.",
        "","| Визуальная сборка | Каналы, реально принятые оптической моделью за оба STOP | Callback сенсоров, оба STOP | Кадров с решающим ранним планом | Движения с опорой | Истинные ближние опоры | EPE, px192 | Удержание, % | PSNR полный / crop8, дБ |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|"]
for arm,label in name.items():
    s=g[arm]["stop"];q=s["quality"]["available"]
    channels=", ".join(f"{k} {v}" for k,v in s["channels"].items())
    lines.append(f"| {label} | {channels} | {s['telemetry']} | {s['used_plan']} | {s['supported']}/2 | {s['eligible']} | {f(q['epe'],5)} | "
                 f"{f(None if q['retention'] is None else 100*q['retention'],2)} | {f(q['full_db'])} / {f(q['crop_db'])} |")
lines+=["","B и BP используют как вход регрессора на PRE и для параметров восстановления POST только выданный 3D-вектор скорости корпуса. "
        "При BP пакет будущего поворота меняет выбор выдержки. Для S поступают IMU, суставы и контакты. Для FP добавлены фактически выданные 3D-команды и 12 суставных целей, "
        "план участвует в назначении выдержки. В POST все сборки используют фактический RAW. У самой штатной политики ходьбы во всех ветвях есть физические датчики. "
        "Истинная поза камеры и коллайдеры служат моделированию света. Они не входят в оптическую голову B.",
        "","| Состояние | Сборка | STOP-кадр | Сигнал → тормоз, нативных мс | Дополнительный выкат, см | При полном подавлении, см | Кадров с опозданием назначения |",
        "|---|---|---:|---:|---:|---:|---:|"]
for n,route in sorted(r["routes"].items()):
    for arm in name:
        v=route["arms"][arm+"/stop"];br=v["brake"];budget=v["budget"]
        lines.append(f"| {n} | {arm[:-1]} | {br['frame'] if br else '—'} | {f(br['native_event_ms'] if br else None,2)} | "
                     f"{f(budget['extra_cm'],2)} | {f(budget['omit_extra_cm'],2)} | {len(v['fallback'])} |")
lines+=["",f"Проверено {cnt['streams']} живых симуляционных потоков, {cnt['frames']} назначенных кадров, {cnt['acks']} квитанций изображения приводом и {cnt['actuator_writes']} записей "
        f"полного 12D актора. По независимой траектории и тем же физическим законам восстановлено {cnt['optical_samples']} световых подвыборок и {cnt['exact_linear']} линейных RGB float64. "
        f"Все {cnt['exact_raw']} шумные RAW и {cnt['exact_post']} улучшенные кадры сверены побайтно. Вклад запрещённых сигналов контролируется полным воспроизведением от разрешённой истории PRE/POST, "
        f"порядком выдачи при совпадении тактов и хешами непосредственных входов. На {cnt['clocks']} ранее исполненных контрольных вмешательств "
        f"приходится {cnt['timing_twins']}/{cnt['streams']} точных двойников фактического применения тормоза или полного продолжения движения. "
        f"Запасной режим выдержки применялся {cnt['fallback']} раз, запасной путь генерации шума — на {cnt['noise_fallback_tiles']} тайлах.",
        "","[Регистрация](REGISTRATION.md) · [Назначения и seeds](design.json) · [Маршруты, сравнения и качество](results.json) · "
        "[Покадровые измерения и происхождение входов](scores) · [Повторить расчёт](reproduce.sh)"]
(root/"README.md").write_text("\n".join(lines)+"\n")
