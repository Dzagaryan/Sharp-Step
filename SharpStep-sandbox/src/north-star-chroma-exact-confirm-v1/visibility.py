"""Descriptive check of externally triggered physics and arrived RGB on every assigned STOP."""
import argparse,json
from pathlib import Path
ROOT=Path(__file__).resolve().parent
def read(p):return json.loads(p.read_text())
def emit(scores,out):
    d=read(ROOT/"design.json")
    rows=[]
    for name,b in d["assignments"]:
        for a in d["arms"]:
            p=scores/(name+"-"+b+"-"+a+"-stop.json");r=read(p)
            physical=r["acquisition"]["frames_with_red_photons"]
            first=r["stop"]
            visible=set(physical)
            labels={key:sum(v["delivered"]["decision"]==key for v in r["detector"]) for key in ("go","stop","unknown")}
            counts={key:sum(v["delivered"]["decision"]==key for v in r["detector"] if v["i"] in visible) for key in labels}
            rows.append(dict(route=name,branch=b,arm=a,red_frames=len(physical),first_rendered_red=physical[0] if physical else None,
                decisions=labels,decisions_in_optically_red_frames=counts,actual_stop=first,
                positive=r["positive"],extra_cm=r["extra_cm"],omit_extra_cm=r["omit_extra_cm"],physical_twin=r["exact_twin"]))
    save=out/"visibility.json"
    save.write_text(json.dumps(rows,indent=2,allow_nan=False)+"\n")
    fail=[v for v in rows if not v["actual_stop"]]
    L=["# Доступность красного сигнала на зарегистрированных STOP","",
       "После первичного чтения квитанций дополнительно сопоставлены фотонная видимость и решение за каждым реально потреблённым кадром. "
       "Кадр считается наблюдающим красный источник, если хотя бы в одной из его 24 подвыборок световой сигнал уже переключён и его поверхность занимает хотя бы один пиксель. "
       "Проверка использует независимо восстановленную физическую проекцию с оригинальным положением камеры, глубиной и материалом. "
       "Этот разбор не меняет полный знаменатель исходного испытания и его критерии.",
       "",f"Среди {len(rows)} STOP-потоков у {len(fail)} отсутствует фактическая запись тормоза. Из них {sum(v['red_frames']==0 for v in fail)} не содержали ни одного кадра с видимой красной поверхностью, "
       f"{sum(v['red_frames']>0 for v in fail)} содержали хотя бы один такой кадр.", "",
       "| Старт | Поворот | Камера | RGB с видимым красным | Первый такой кадр | STOP / GO / неизвестно в красных кадрах | Весь поток STOP/GO/неизвестно | Запись тормоза | Доп. выкат, см |",
       "|---|---|---|---:|---:|---|---|---|---:|"]
    for v in rows:
        rr=v["decisions_in_optically_red_frames"];ll=v["decisions"];t=v["actual_stop"]
        L.append(f"| {v['route'][-2:]} | {v['branch']} | {v['arm']} | {v['red_frames']} | {v['first_rendered_red'] if v['first_rendered_red'] is not None else '—'} | "
                 f"{rr['stop']}/{rr['go']}/{rr['unknown']} | {ll['stop']}/{ll['go']}/{ll['unknown']} | {t['tick'] if t else '—'} | {v['extra_cm']:.2f} |")
    L+=["","[Основной подтверждающий отчёт](README.md) · [Машиночитаемые состояния](visibility.json) · [Протокол](REGISTRATION.md)"]
    (out/"OBSERVABILITY.md").write_text("\n".join(L)+"\n")
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--scores",type=Path,default=ROOT/"scores");p.add_argument("--out",type=Path,default=ROOT);a=p.parse_args();emit(a.scores,a.out)
