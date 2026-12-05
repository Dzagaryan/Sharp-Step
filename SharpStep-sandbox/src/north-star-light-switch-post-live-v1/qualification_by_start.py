import json,sys
from pathlib import Path
import numpy as np
from summarize_post import old,read,ag
R=Path(__file__).resolve().parent
def quality(path,arm,kind):
    d=read(R/"design.json");br=dict(d["assignments"])[path]
    return read(R/"scores"/("-".join([path,br,arm,kind])+".json"))
def paired(ref,test):
    v=old.pair(ref,test);den=v["endpoints"];pair=[(a,b) for a,b in zip(ref["video"]["windows"],test["video"]["windows"],strict=True) if a["first"]+11<v["common_frames"] and not a["tail"]]
    assert sum(a["eligible"] for a,b in pair)==den
    ret=sum(a["eligible"]*(b["scores"]["available"]["retention"]-a["scores"]["available"]["retention"]) for a,b in pair if a["eligible"])/den if den else None
    good=den>0 and v["common_epe_gain"]>=-.020 and ret>=-.030 and all(x>=-.10 for x in v["common_psnr_gain_db"].values())
    return dict(noninferior=good,epe_gain=v["common_epe_gain"],retention_delta=ret,psnr=v["common_psnr_gain_db"],endpoints=den,frames=v["common_frames"],fork=v["fork_native_s"],northstar_image=good and v["common_epe_gain"]>=.020)
def main(out):
    d=read(R/"design.json");a=read(R/"results.json");paths={};rows=[];counts={}
    for kind in ("stop","go"):
        cs=dict(f_quality_vs_L=0,f_project_image_vs_L=0,f_gain5_vs_eligible=0,f_joint_noninferior_and_gain5=0,f_gain5_vs_S=0,actual_event_ok=0)
        for n,br in d["assignments"]:
            raw={arm:quality(n,arm,kind) for arm in d["arms"]}
            metrics={arm:ag([v]) for arm,v in raw.items()}
            against={arm:paired(raw["L"],v) for arm,v in raw.items()}
            valid=[arm for arm in ("L","S","F8") if metrics[arm]["pace"]==1 and metrics[arm]["common_p95"]<=1000/30 and against[arm]["noninferior"]]
            best=min(valid,key=lambda arm:metrics[arm]["common_p95"]) if valid else None
            f=metrics["F"]["common_p95"];gain=metrics[best]["common_p95"]-f if best else None
            g_s=metrics["S"]["common_p95"]-f;proc=against["F"];event=raw["F"]["timely"] if kind=="stop" else not raw["F"]["false_frames"]
            x=dict(compare_to_L=against,eligible=valid,fastest=best,common_center_p95={arm:v["common_p95"] for arm,v in metrics.items()},gain_ms=gain,gain5=gain is not None and gain>=5.,g_s=g_s,event_ok=event)
            paths[n+"/"+kind]=x
            for k,z in (("f_quality_vs_L",proc["noninferior"]),("f_project_image_vs_L",proc["northstar_image"]),("f_gain5_vs_eligible",x["gain5"]),("f_joint_noninferior_and_gain5",proc["noninferior"] and x["gain5"]),("f_gain5_vs_S",g_s>=5),("actual_event_ok",event)):
                cs[k]+=int(z)
            rows.append([n[-2:],kind,",".join(valid),best or "—",f,gain,proc["epe_gain"],100*proc["retention_delta"],proc["psnr"]["full_db"],proc["psnr"]["crop_db"],int(proc["noninferior"]),int(x["gain5"])])
        counts[kind]=cs
    j=dict(primary={k:dict(absolute=a["groups"][k+"/F8"]["quality"],common=a["contrasts"][k+"/F8_RAW/F8"]) for k in ("stop","go")},counts=counts,paths=paths)
    out.mkdir(parents=True,exist_ok=True);(out/"by-start.json").write_text(json.dumps(j,indent=1)+"\n")
    s=["# Парная приёмка по четырём известным стартам","",
       "В F8+Photon при STOP достигнуты EPE 0,22807 px192, PSNR full/crop8 30,267/30,138 дБ. При GO — 0,25723 px192 и 28,463/28,329 дБ. При сравнении с F8-RAW для каждого материала совпали все 408 физических центров и 32 неперекрывающихся окна; 498 общих ближних опор при STOP и 417 при GO. Привод и позы F8+Photon и F8-RAW на каждом маршруте одинаковы. В среднем по четырём стартам выигрыш EPE составил 0,01633 px [−0,01288; +0,04554] при STOP и 0,01425 px [−0,02195; +0,05044] при GO (парный двусторонний t-интервал, df=3). С учётом числа опор он равен 0,01906 и 0,02093 px соответственно. Границы уверенности на четырёх стартах не устанавливают улучшение EPE даже выше нуля.",
       "","Для каждого старта отдельно кандидаты F8, L и S с одинаковым Photon сравниваются с сильной L по полному общему префиксу движения. Кандидат пригоден при потере EPE ≤0,020 px, удержания ≤3 п.п., полного и crop8 PSNR ≤0,10 дБ, прошедшем темпе и общем p95 ≤33,333 мс. Для периферийных режимов открытого симулятора это описательная проверка точечных значений. Порождающий эталон L входит в число соперников. Выигрыш скорости F равен наименьшему p95 пригодного некомуандного соперника минус p95 F на всех 102 запланированных кадрах; сама F из выбора исключена. Фактический STOP/GO отражён отдельно, чтобы отказ общего датчика на 04 не убрал этот знаменатель.","",
       "| Старт | Событие | Пригодные | Быстрейший | F p95, мс | Выигрыш F, мс | Выигрыш F к L в EPE, px | Δудерж., п.п. | ΔPSNR к L | Δcrop8 к L | F в допусках к L | ≥5 мс |",
       "|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    s+=["| "+" | ".join(f"{w:.5f}" if isinstance(w,float) else str(w) for w in row)+" |" for row in rows]
    for k,c in counts.items():
        s+=["",f"{k.upper()}: F выдержала допуски качества к L на {c['f_quality_vs_L']}/4, улучшила EPE на ≥0,020 с теми же ограничениями на {c['f_project_image_vs_L']}/4. Выигрыш ≥5 мс перед самым быстрым пригодным соперником достигнут на {c['f_gain5_vs_eligible']}/4, одновременно с допусками F к L — на {c['f_joint_noninferior_and_gain5']}/4. При сравнении по времени только с S порог đạtнут на {c['f_gain5_vs_S']}/4. Фактическое действие правильно в {c['actual_event_ok']}/4."]
    s+=["","[Исходные значения по стартам и аппаратным часам](by-start.json) · [Основной отчёт](README.md)."]
    (out/"BY_START.md").write_text("\n".join(s).replace("некомуандного","некомандного").replace("đạtнут","достигнут")+"\n")
if __name__=="__main__":main(Path(sys.argv[1]) if len(sys.argv)>1 else R)
