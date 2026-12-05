"""Independent verification of the paired contrasts and their Markdown presentation."""
import hashlib
import json
import math
from pathlib import Path
from statistics import mean
ROOT=Path(__file__).resolve().parent
read=lambda p:json.loads(p.read_text())
res=read(ROOT/"results.json")
rows=[read(p) for p in sorted((ROOT/"cases").glob("*.json"))]
assert len(rows)==9 and res["actual_clean_plus_noisy_replays"]==180 and res["counterfactual_replays"]==6
assert all(r["changed_history_frames"]==([36,37,38] if r["actual_at_36"]==2 else []) for r in rows)
assert len(set(r["wire"]["wire_sha256"] for r in rows))==3
for seed in ("fork-01","fork-02","fork-03"):
    group=[r for r in rows if r["case"].startswith(seed)]
    assert len(group)==3 and len(set(r["wire"]["strict_sensor_signature"] for r in group))==1
fields=("epe_px192","retention","psnr_full_db","psnr_crop8_db")
for win,d in res["windows"].items():
    for arm,g in d["metrics"].items():
        for k in fields:assert math.isclose(mean(r["windows"][win]["methods"][arm][k] for r in rows),g[k],abs_tol=1e-12)
    for k in fields:
        sign=-1 if k=="epe_px192" else 1
        f=lambda c:d["metrics"][c][k]*sign
        i=f("CC")-f("SC")-f("CS")+f("SS")
        assert abs(i-d["contrasts"]["interaction"][k])<1e-12
assert res["checked_native_photon_s"]==156 and res["old_secondary_window_matched_SHA"]==18
def n(value,fmt=3,signed=False):return (format(value,("+" if signed else "")+"."+str(fmt)+"f")).replace(".",",").replace("-","−")
def table_values(d,delta=False):
    return " | ".join(n(d[k]*(100 if k=="retention" else 1),5 if k=="epe_px192" else (2 if k=="retention" else 3),delta) for k in fields)
def table_metrics(d):
    labels={"SS":"S выбирает выдержку, S ведёт CNN","CS":"C выбирает выдержку, S ведёт CNN","SC":"S выбирает выдержку, C ведёт CNN","CC":"C выбирает выдержку и ведёт CNN","photon_s":"GS8 и быстрый photon_s"}
    return "\n".join(["| Режим | EPE, px192 ↓ | Удержание, % ↑ | PSNR полный, дБ ↑ | PSNR crop8, дБ ↑ |","|---|---:|---:|---:|---:|"]+[f"| {label} | {table_values(d['metrics'][key])} |" for key,label in labels.items()])
def table_gains(d):
    labels={"pre_only":"Только подготовка (CS против SS)","post_only":"Только восстановление (SC против SS)","interaction":"Взаимодействие двух изменений","joint":"Оба этапа (CC против SS)","pre_given_post_C":"Подготовка, когда CNN уже использует C","post_given_pre_C":"Восстановление, когда камера уже использует C","main_pre":"Подготовка, среднее по двум типам восстановления","main_post":"Восстановление, среднее по двум типам подготовки","joint_vs_photon_s":"Оба этапа против быстрого photon_s"}
    return "\n".join(["| Сравнение | Выигрыш EPE, px192 | Изменение удержания, п.п. | ΔPSNR полный, дБ | ΔPSNR crop8, дБ |","|---|---:|---:|---:|---:|"]+[f"| {label} | {table_values(d['contrasts'][key],True)} |" for key,label in labels.items()])
def gate(g):
    names={"epe":"снижение EPE ≥0,020 px192","retention":"удержание ≥−3 п.п.","full":"полный PSNR ≥−0,10 дБ","crop8":"PSNR crop8 ≥−0,10 дБ"}
    yes=[label for k,label in names.items() if g[k]]
    no=[label for k,label in names.items() if not g[k]]
    if not no:return "Пройдены все четыре показателя."
    return "Пройдены "+", ".join(yes)+". Ниже порога — "+", ".join(no)+"."
def seedtable(w):
    d=res["windows"][w]["per_seed"]
    return "\n".join(["| Начальное условие | Только подготовка | Только восстановление | Взаимодействие | Оба в сравнении с SS | Оба в сравнении с photon_s |","|---|---:|---:|---:|---:|---:|"]+["| "+s+" | "+" | ".join(n(d[s]["contrasts"][k]["epe_px192"],5,True) for k in ("pre_only","post_only","interaction","joint","joint_vs_photon_s"))+" |" for s in d])
pieces=["# Что дают команды до съёмки, после и на двух этапах одновременно", ""]
for win,label,ids in (("primary","Первичное окно","30–41"),("secondary","Дополнительное окно","36–47")):
    d=res["windows"][win];c=d["contrasts"]
    if win=="primary":
        joint=c["joint"];pr=c["pre_only"];po=c["post_only"];inter=c["interaction"]
        pieces.extend([f"**На первичном окне общий выигрыш в ошибке сопровождения составил {n(joint['epe_px192'],5,True)} px192 при целевых +0,02000.** При отдельных изменениях подготовка дала {n(pr['epe_px192'],5,True)}, восстановление {n(po['epe_px192'],5,True)} px192. Вклад взаимодействия в одновременный результат составил {n(inter['epe_px192'],5,True)} px192. Положительный знак в таблицах изменений означает улучшение, в том числе снижение EPE. [Зарегистрированный протокол](REGISTRATION.md) · [Результаты и проверки порогов](results.json)",""])
    pieces.extend([f"## {label}, кадры {ids}","",f"На девяти сохранённых путях резкий геометрический эталон дал {d['eligible']} пригодных ближних точек. Веса трёх начальных условий равны, внутри каждого поровну взвешены поворот влево, вправо и удержание курса. EPE приведена к ширине 192 пикселя. Фактические размеры RGB 384×216.","",table_metrics(d),"",table_gains(d),"",
                   "**Оба этапа по отношению к CNN с полным сенсорным входом на обоих этапах.** "+gate(d["gates"]["joint"]),
                   "", "**Оба этапа по отношению к быстрому GS8 photon_s.** "+gate(d["gates"]["joint_vs_photon_s"]),"",
                   "Разбивка выигрыша EPE по начальным условиям, px192.","",seedtable(win),""])
max_pre=[]; max_post=[]
for r in rows:
    for cell in ["CS","CC"]:max_pre.append(abs(r["previous_actual_pre_C_outputs"][cell]["epe_delta_px"]));max_post.append(abs(r["previous_actual_pre_C_outputs"][cell]["full_delta_db"]))
pieces.extend(["## Происхождение данных и границы вывода","",
"Один и тот же CNN с весами 44b38ee7… получает текущий RGB и два предыдущих кадра. До съёмки сенсорный алгоритм в журнале выбрал GS8 на кадре №36 во всех девяти случаях. Алгоритм с реально полученным preview выбрал GS2 на шести поворотах и GS8 при трёх удержаниях. В остальных кадрах обе камеры работали с GS8. После съёмки общая сеть использует прогноз пяти поз от полного сенсорного алгоритма либо его обновление по команде preview60. Глубина, доступная CNN, зафиксирована на 1,5 м. Быстрый photon_s всегда получает тот же GS8 и те же сенсорные данные. [Проверка входных RGB, истории, поз и фактической доставки команд](cases/)","",
f"Воспроизведены 180/180 действительно зарегистрированных RGB на кадрах 28–47 с совпадением SHA как до, так и после добавления шумов. Ещё шесть альтернативных GS8 на кадре №36 поворотных ветвей совпали с прошлым оптическим расчётом. Поддержка каждой выдержки рассчитана по 24 подкадрам с прежним зерном фотонного шума. У шести поворотов входы двух CNN-историй различаются ровно на кадрах 36, 37 и 38. У трёх удержаний все четыре режима дают идентичные изображения. Быстрый photon_s восстановил фактические выходы побитово на {res['checked_native_photon_s']}/156 общих кадрах. На дополнительном окне все 18/18 ранее вычисленных серий CNN для реально исполненной экспозиции побитово воспроизведены. [Машинный результат](results.json) · [Контрольные суммы](completed.sha256)","",
"Это повторный оптический анализ записанных траекторий Go2 в PhysX. Контрфактические изображения не меняли последующие позы робота. Два окна перекрываются и проверяют разные моменты начала сопровождения. Три исходных условия дают разработческий результат. Время от экспозиции до привода, устойчивость замкнутого управления и перенос на новые условия требуют собственных наблюдений.",""])
(ROOT/"README.md").write_text("\n".join(pieces))
