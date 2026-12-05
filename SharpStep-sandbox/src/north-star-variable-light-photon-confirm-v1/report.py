import argparse,json
from pathlib import Path
ROOT=Path(__file__).resolve().parent
def f(v,n=4):return "—" if v is None else f"{v:.{n}f}".replace(".",",")
def table(h,rows):return ["","| "+" | ".join(h)+" |","|"+"|".join(["---"]*len(h))+"|",*["| "+" | ".join(map(str,r))+" |" for r in rows]]
def main(out):
    r=json.loads((out/"results.json").read_text());d=json.loads((ROOT/"design.json").read_text());c=r["counts"];g=r["groups"]
    passed=sum(sum(v["primary_gates"].values()) for v in r["contrasts"].values() if v["primary_gates"])
    text=["# Независимая проверка GS8 + Photon на новых стартах Go2","",
       f"Первичная проверка прошла {passed}/12 зарегистрированных статистических границ; проверка темпа — {c['pace']}/{c['streams']} потоков. На 12 новых стартах с независимой геометрией и освещением камера сняла {c['frames']} полных кадров и {c['subsamples']} физических подвыборок. С {c['acks']} моторными квитанциями сопоставлены {c['actors']} действительных 12-мерных выходов актора. Для каждого старта исполнили по 12 калибровок торможения, всего {c['calibrations']}. Результат касается нативной симуляции при ступенчатой смене фотонного потока, идеальной компенсации яркости и фиксированной вычислительной станции.",
       "","Первичная пара имеет одинаковый фиксированный затвор 8 мс. R8 подаёт шумный RGB прямо детектору и приводу. F8 оценивает шум текущего RAW и применяет локальный Wiener 5×5 (Photon). L изменяет выдержку 8/20 мс по фотошуму собственного прошлого кадра i−2 после его фактического использования моторным контуром. У F8 и L общий цифровой фильтр. Все 24 подвыборки каждого переходного кадра интегрированы с физическим уровнем света в их действительное время.",
       "","## Первичные доверительные границы","",
       "Единица анализа — весь маршрут. Колонки full и crop8 показывают F8 минус R8; для них нужна положительная нижняя граница. Следующие три разности определены как потери F8. EPE — средняя по маршрутам на тождественных опорах; удержание в процентных пунктах. Разность p95 рассчитывается из двух полных распределений времени, пропущенный запланированный кадр получает бесконечный возраст. Каждая приведённая односторонняя граница имеет уровень 99,5833%, вместе 12 первичных проверок дают поправку Бонферрони для семейного риска 5%. Перевыбирались 100000 наборов целых маршрутов одним фиксированным seed."]
    rows=[]
    for k in ("stop","go"):
        z=r["contrasts"][k+"/R8/F8"]
        for key,name,limit,factor,side in (("full","Прирост PSNR full, дБ",">0",1,"lower"),("crop","Прирост PSNR crop8, дБ",">0",1,"lower"),
              ("epe","Потеря EPE, px192","≤0,020",1,"upper"),("retention","Потеря удержания, п.п.","≤3",100,"upper"),
              ("age_loss","Потеря общего p95, мс","≤1",1,"upper"),("absolute_age","Абсолютный p95 F8, мс","≤33,333",1,"upper")):
            v=z["metrics"][key];mul=lambda a:None if a is None else a*factor
            rows.append([k,name,f(mul(v["observed"])),f(mul(v[side])),limit,"да" if z["primary_gates"][key] else "нет",v.get("supported_starts",12)])
    text+=table(["Сигнал","Показатель","Оценка","Зарегистрированная граница","Порог","Прошёл","Стартов"],rows)
    for k in ("stop","go"):
        z=r["contrasts"][k+"/R8/F8"];p=z["practical_psnr"]
        text+=["",f"{k.upper()}: нижняя граница практического ориентира +0,5 дБ достигнута для полного кадра — {'да' if p['full'] else 'нет'}, crop8 — {'да' if p['crop'] else 'нет'}. Общий префикс обоих моторных исполнений охватывает {z['common_frames']} кадров, {z['common_windows']} полных окон и {z['common_3d']} ближних опор. В {z['forked']}/12 парах моторное движение разошлось."]
    text+=["","## Абсолютные показатели и применение мотором","",
        "Полный PSNR усреднён по каждому фактически образованному RGB относительно его собственного резкого физического центра. Для описательного абсолютного EPE используются все предусмотренные близкие 3D-опоры (агрегирование по их числу); равновесные маршрутные парные разности приведены в первичной таблице. Общий p95 измерен от центра плановой сетки; собственный — от физического центра кадра, оценённого по двум реально выполненным позам. Все p95 измерены непосредственно по журналу того же frame_id."]
    rows=[]
    for k,z in g.items():
        kind,arm=k.split("/");q=z["quality"]
        rows.append([kind,arm,f"{z['gs8']}/{z['gs20']}",f(q["epe"],5),f(q["retention"]*100,2) if q["retention"] is not None else "—",
          f(q["full_db"],3),f(q["crop_db"],3),z["endpoints"],f(z["common_p95"],3),f(z["own_ack_p95"],3),f(z["stages"]["raw_to_output"],3),
          f'{z["ack"]}/{z["assigned"]}',f'{z["pace"]}/{z["runs"]}',f'{z["timely"] if kind=="stop" else z["false_routes"]}/{z["runs"]}'])
    text+=table(["Сигнал","Камера","8/20 мс","EPE","Удержание, %","PSNR","Crop8","Опоры","Общий p95, мс","Физический p95","RAW→выход p95","Доставлено","Темп","В срок STOP / ложный GO"],rows)
    text+=["","## Вторичное сравнение GS8 + Photon с L + Photon","",
        "Здесь фотометрическое восстановление одинаково. Положительный знак в таблице означает пользу F8. Нижние односторонние границы 95% по стартам вторичны, без поправки первичной семьи. Для проектной научной цели нужны одновременно выигрыш p95 ≥5 мс, улучшение EPE ≥0,020 px, удержание в пределах 3 п.п. и PSNR в пределах 0,10 дБ относительно сильной L."]
    rows=[]
    for k in ("stop","go"):
        z=r["contrasts"][k+"/L/F8"];n=z["northstar_secondary"];m=z["metrics"]
        gain=lambda x,y,k_:(None if m[x][y] is None else k_*m[x][y])
        for key,label,sgn,gate in (("age_loss","Выигрыш p95, мс",-1,"age_gain5"),("epe","Снижение EPE, px192",-1,"epe_gain_020"),
             ("full","Разница PSNR full, дБ",1,"full_guard"),("crop","Разница PSNR crop8, дБ",1,"crop_guard"),("retention","Разница удержания, п.п.",-100,"retention_guard")):
            rows.append([k,label,f(gain(key,"observed",sgn)),f(gain(key,"upper" if sgn<0 else "lower",sgn)),"да" if n[gate] else "нет"])
    text+=table(["Сигнал","F8 относительно L","Оценка","Нижняя граница 95%","Проектный порог"],rows)
    rows=[]
    dose=json.loads((out/"doses.json").read_text())
    for state,br in d["assignments"]:
        ds=dose[state];base=ds[0]["excursion_m"];valid=[v["tick"] for v in ds if v["tick"] is not None and v["excursion_m"]-base<=.05+1e-9]
        for arm in d["arms"]:
            z=r["routes"]["/".join((state,"stop",arm))];p=z["stop"];late=[t for t in valid if t>z["last_safe"]]
            rows.append([state[-2:],br,arm,z["first_red"] if z["first_red"] is not None else "—",p["tick"] if p else "—",z["last_safe"],",".join(map(str,late)) or "—",
              f(z["extra_cm"],2),f(z["omit_extra_cm"],2),"да" if z["timely"] else "нет"])
    text+=["","## Нативное торможение","",
          "Конец непрерывного безопасного префикса определяется первым выходом за +5 см. Он не исключает более поздней одиночной дозы в пределах допуска. В таблице указаны любые такие такты, отдельно от фактического применения каждой камеры. Для GO нужна сохранённая команда движения."]+table(["Старт","Поворот","Камера","Первый видимый красный кадр","Фактический STOP","Конец префикса","Позднейшие подходящие дозы","Лишний путь, см","При пропуске, см","Успешно"],rows)
    text+=["","[Предварительная регистрация](REGISTRATION.md) · [Полные данные и парные результаты](results.json) · [Каждая физическая доза](doses.json) · [Воспроизвести](reproduce.sh)"]
    (out/"README.md").write_text("\n".join(text)+"\n")
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--out",type=Path,default=ROOT);main(p.parse_args().out)
