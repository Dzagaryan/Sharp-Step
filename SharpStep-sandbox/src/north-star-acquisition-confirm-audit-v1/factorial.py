"""Secondary paired PRE × digital restoration decomposition from already verified delivered streams."""
import json
from pathlib import Path

import numpy as np
from scipy.stats import t

ROOT=Path(__file__).resolve().parent
contrasts={
    "PRE, исходный RGB":(-1,0,1,0),
    "POST, сенсорная выдержка":(-1,1,0,0),
    "PRE и POST вместе":(-1,0,0,1),
    "PRE, с одинаковым восстановлением":(0,-1,0,1),
    "POST, выдержка по плану":(0,0,-1,1),
    "Взаимодействие PRE × POST":(1,-1,-1,1),
}
arrays={key:[] for key in ("epe","retention","full_db","crop_db")}
for p in sorted((ROOT/"routes").glob("*.json")):
    modes=json.loads(p.read_text())
    s,c=[modes[x+"/stop"]["quality"] for x in ["Sm6x","Pm6x"]]
    assert s["reference_sha"]==c["reference_sha"] and s["eligible"]==c["eligible"]
    for key, rows in arrays.items():
        row=[group["scores"][k][key] for group,k in [(s,"raw"),(s,"available"),(c,"raw"),(c,"available")]]
        assert all(x is None for x in row) or all(x is not None for x in row)
        if row[0] is not None:
            rows.append(row)
def pair_summary(v):
    mean=float(np.mean(v))
    delta=float(t.ppf(.975,len(v)-1)*np.std(v,ddof=1)/np.sqrt(len(v)))
    return dict(routes=len(v),mean=mean,ci95=[mean-delta,mean+delta])
results={}
for key,rows in arrays.items():
    a=np.asarray(rows)
    scale={"epe":-1,"retention":100}.get(key,1)
    results[key]={"means":a.mean(axis=0).tolist(),"effects":{name:pair_summary(scale*(a@coeff)) for name,coeff in contrasts.items()}}
    e=results[key]["effects"]
    np.testing.assert_allclose(e["PRE и POST вместе"]["mean"],e["PRE, исходный RGB"]["mean"]+e["POST, сенсорная выдержка"]["mean"]+e["Взаимодействие PRE × POST"]["mean"],atol=1e-12)
(ROOT/"factorial.json").write_text(json.dumps(results,indent=2,ensure_ascii=False)+"\n")
def fmt(x,n=3):
    return f"{x:.{n}f}".replace(".",",")
lines=["# Что изменили выдержка, восстановление и их сочетание",
       "","Дополнительный разбор после завершения заранее зарегистрированной проверки. Во всех четырёх вариантах была одна и та же ускоренная виртуальная камера. До экспозиции выдержку выбирали либо по датчикам, либо по датчикам и уже выданному плану. После экспозиции сравниваем сохранённый исходный RGB с реально доставленным кадром после сенсорной геометрической коррекции и Photon. Цифровой восстановитель одинаков для обоих способов съёмки.",
       "","| Сборка | EPE, px192 | Удержание, % | Полный PSNR, дБ | PSNR crop8, дБ |","|---|---:|---:|---:|---:|"]
for i,name in enumerate(("Датчики, исходный RGB","Датчики, восстановленный RGB","Датчики и план, исходный RGB","Датчики и план, восстановленный RGB")):
    e,r,f,c=[results[k]["means"][i] for k in arrays]
    lines.append(f"| {name} | {fmt(e,5)} | {fmt(100*r,2)} | {fmt(f)} | {fmt(c)} |")
lines.extend(["","| Парные изменения | Уменьшение EPE, px192 и 95% интервал | Удержание, п.п. | Полный PSNR, дБ | PSNR crop8, дБ |","|---|---:|---:|---:|---:|"])
for name in contrasts:
    e,r,f,c=[results[k]["effects"][name] for k in arrays]
    lo,hi=e["ci95"]
    lines.append(f"| {name} | {fmt(e['mean'],5)} [{fmt(lo,5)}, {fmt(hi,5)}] | {fmt(r['mean'],2)} | {fmt(f['mean'])} | {fmt(c['mean'])} |")
lines.extend(["","В базовой ячейке для суммарного эффекта выдержку выбирают немедленные датчики и оценивается исходный RGB. Взаимодействие показывает, насколько восстановление меняет эффект от доступа к плану. Строки представляют разные контрасты одного опыта, каждый из 12 маршрутов весит одинаково. EPE и удержание известны на 10 маршрутах со 111 общими ориентирами, обе PSNR — на всех 12. В каждом маршруте использованы 12 кадров f36…47 до светового события. Интервалы описательные, парные по маршрутам. Команда входит в выбор выдержки. В данном дизайне её дополнительное использование в цифровом восстановителе не проверяется.",
             "","Исходный RGB сохранён при выполнении всех траекторий, но привод в этих четырёх зарегистрированных сборках получал восстановленное изображение. Время применения, сроки торможения и выкат варианта, который управлялся бы по сырому изображению, не измерялись. [Первичный моторный результат](README.md) · [Все контрасты и интервалы](factorial.json) · [Ранее проведённая отдельная абляция команд на обоих этапах](../north-star-preview-combined-v1/README.md)"])
(ROOT/"FACTORIAL.md").write_text("\n".join(lines)+"\n")
