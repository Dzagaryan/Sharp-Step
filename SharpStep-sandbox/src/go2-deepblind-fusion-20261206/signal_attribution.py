"""Decompose a retrained gain into a fixed-input change in weights and a fixed-weight change in input."""
import argparse
import numpy as np
from confirmed_pairs import sources, rows
from data import read
from selection import digest
from study_data import HERE, write_rows

ROOT=HERE/"signal-attribution"
CONTRASTS=(("commands_after_sensors","path_sensors","no_commands"),
           ("sensors_after_commands","path_commands","no_sensors"))


def decompose(pooled,draws):
    def components(matrix):
        a,b,c=matrix.T
        return np.array([100*(a-b)/a,100*(b-c)/a,100*(a-c)/a])
    mse=pooled.mean(0)
    value=components(mse)
    sampled=components(pooled[draws].mean(1))
    np.testing.assert_allclose(sampled[0]+sampled[1],sampled[2],rtol=0,atol=2.e-12)
    return mse,value,np.quantile(sampled,[.025,.975],axis=1)


def measure(stage):
    freeze,results,roster=sources(stage)
    ready=results/"gains.csv"
    partial=results/"completed-pairs.csv"
    if not freeze.is_file() or not (ready.is_file() or partial.is_file()):
        return []
    lock=read(freeze)
    seeds=lock["seeds"]
    if len(set(seeds))!=3:raise ValueError("Incomplete paired initializations")
    all_labels=rows(roster)
    key=lambda r:(r["family"],r["route"],r["frame"])
    keys=set(map(key,all_labels))
    strong=sorted(key(r) for r in all_labels if int(r["strong"]))
    if len(keys)!=len(all_labels):raise ValueError("Repeated cohort frame")
    families=sorted({k[0] for k in strong})
    by=[[k for k in strong if k[0]==f] for f in families]
    draws=np.random.default_rng(126206).integers(len(families),size=(20000,len(families)))
    if ready.is_file():
        headline={(r["arch"],r["comparison"]):r for r in rows(ready) if r["condition"]=="native" and r["group"]=="strong"}
    else:
        headline={(r["arch"],r["comparison"]):r for r in rows(partial)}
    path=ROOT/f"series-{stage}"
    effects=[];records=[]
    aggregates={}
    def errors(source):
        if source not in aggregates:
            values=rows(source);bank={key(r):float(r["mse"]) for r in values}
            if set(bank)!=keys or len(values)!=len(keys):raise ValueError(source)
            aggregates[source]=np.array([np.mean([bank[k] for k in g]) for g in by])
        return aggregates[source]
    for arch in dict.fromkeys((lock["selected"]["full"],lock["selected"]["balanced"])):
        for comparison,base,disabled in CONTRASTS:
            if (arch,comparison) not in headline:continue
            sources_by_seed=[(results/f"{arch}-{base}-{s}"/"native.csv",results/f"{arch}-full-{s}"/(disabled+".csv"),
                              results/f"{arch}-full-{s}"/"native.csv") for s in seeds]
            if not all(p.is_file() for triple in sources_by_seed for p in triple):continue
            arrays=np.array([[errors(p) for p in triple] for triple in sources_by_seed]).transpose(0,2,1)
            for i,s in enumerate(seeds):
                for f,vector in zip(families,arrays[i],strict=True):
                    records.append(dict(arch=arch,contrast=comparison,seed=s,family=f,model_without=vector[0],
                                        full_disabled=vector[1],full_enabled=vector[2]))
            pooled=arrays.mean(0)
            mse,value,interval=decompose(pooled,draws)
            primary=headline[arch,comparison]
            np.testing.assert_allclose([value[-1],*interval[:,-1]], [float(primary[k]) for k in ("gain","low","high")],rtol=0,atol=2e-8)
            row=dict(arch=arch,contrast=comparison,frames=len(strong),routes=len({k[1] for k in strong}),families=len(families),
                     seeds=len(seeds),mse_without=mse[0],mse_disabled=mse[1],mse_enabled=mse[2],freeze_sha256=digest(freeze))
            for j,name in enumerate(("weights","input","total")):
                row[name]=value[j];row[name+"_low"],row[name+"_high"]=interval[:,j]
            effects.append(row)
    if effects:
        write_rows(path/"family-seeds.csv",records);write_rows(path/"effects.csv",effects)
    return effects


def subgroups(stage):
    freeze,results,_=sources(stage)
    required=[results/(name+".csv") for name in ("families","groups","gains")]
    if not freeze.is_file() or not all(p.is_file() for p in required):return []
    lock=read(freeze)
    groups=("strong","strong_cmd_response","strong_cmd_near_contact","strong_impact","strong_support_change","strong_joint_gap")
    counts={r["group"]:r for r in rows(results/"groups.csv")}
    published={(r["group"],r["arch"],r["comparison"]):r for r in rows(results/"gains.csv") if r["condition"]=="native"}
    archive={}
    for r in rows(results/"families.csv"):
        if r["group"] in groups and r["condition"] in ("native","no_sensors","no_commands"):
            archive.setdefault((r["group"],r["arch"],r["arm"],r["condition"]),{})[r["family"]]=float(r["mse"])
    effects=[]
    for group in groups:
        if group not in counts or int(counts[group]["families"])<2:continue
        for arch in dict.fromkeys((lock["selected"]["full"],lock["selected"]["balanced"])):
            for name,base,disabled in CONTRASTS:
                cols=[archive.get((group,arch,arm,mode)) for arm,mode in ((base,"native"),("full",disabled),("full","native"))]
                if not all(cols):continue
                families=sorted(cols[0])
                if any(set(col)!=set(families) for col in cols) or len(families)!=int(counts[group]["families"]):
                    raise ValueError((group,arch,name))
                pooled=np.array([[col[f] for col in cols] for f in families])
                draws=np.random.default_rng(126206).integers(len(families),size=(20000,len(families)))
                mse,value,interval=decompose(pooled,draws)
                primary=published[group,arch,name]
                np.testing.assert_allclose([value[-1],*interval[:,-1]], [float(primary[k]) for k in ("gain","low","high")],rtol=0,atol=2e-8)
                out=dict(group=group,arch=arch,contrast=name,frames=counts[group]["frames"],routes=counts[group]["routes"],
                         families=len(families),mse_without=mse[0],mse_disabled=mse[1],mse_enabled=mse[2])
                for i,term in enumerate(("weights","input","total")):
                    out[term]=value[i];out[term+"_low"],out[term+"_high"]=interval[:,i]
                effects.append(out)
    if effects:write_rows(ROOT/f"series-{stage}"/"subgroups.csv",effects)
    return effects


def report(sheet,tab,num,display):
    entries=[];first=None;targeted=[]
    for stage in (1,2,3):
        narrow=subgroups(stage)
        if stage==1:targeted=narrow
        for r in measure(stage):
            def interval(name):
                return num(r[name],3)+" ["+num(r[name+"_low"],3)+"; "+num(r[name+"_high"],3)+"]"
            signal="Команды" if r["contrast"]=="commands_after_sensors" else "Датчики"
            entries.append([str(stage)+" · "+display(r["arch"]),signal,r["frames"],interval("weights"),interval("input"),interval("total")])
            if stage==1 and signal=="Команды" and first is None:
                first=r
    if not entries:return
    intro=("<p>Деблюрер выдаёт полный резкий RGB. Для строки «Команды» исходная модель обучена на входах картинка + траектория камеры + "
           "сырые датчики. Для строки «Датчики» исходные входы — картинка + траектория камеры + команды. В обоих случаях полная модель "
           "обучена на картинке + той же траектории камеры + командах + датчиках. Траектория предсказана по датчикам.</p>")
    table=tab(["Серия и надстройка DeepBlind","Добавленный вход","Сильные кадры","Замена весов при выключенном входе, п. п.",
               "Включение входа на полных весах, п. п.","Полное снижение MSE, %"],entries)
    ending=("<p>В первом столбце эффектов меняются веса при одинаковых данных. Во втором включается правильный сигнал при одних весах. "
            "Оба эффекта выражены относительно ошибки исходной модели и в сумме дают итог. 95%-е интервалы получены по 24 семействам, "
            "после усреднения по трём парным обучениям. Разложение относится к указанному порядку замен.</p>")
    if first:
        ending+=("<p>В первой серии модель, обученная без команд, дала MSE "+num(first["mse_without"],4)+
                 ". Полная модель при отключённых командах дала "+num(first["mse_disabled"],4)+", при включённых — "+
                 num(first["mse_enabled"],4)+". Почти вся разница между отдельно обученными моделями уже наблюдалась "
                 "при отключённых командах. Интервал эффекта включения правильной команды на этих весах включает ноль.</p>")
    if first and targeted:
        part={r["group"]:r for r in targeted if r["arch"]==first["arch"] and r["contrast"]=="commands_after_sensors"}
        def brief(r):
            return num(r["input"],3)+" п. п. ["+num(r["input_low"],3)+"; "+num(r["input_high"],3)+"]"
        a,b=part.get("strong_cmd_response"),part.get("strong_cmd_near_contact")
        if a and b:
            ending+=("<p>Вклад включения команды на сильных кадрах со сменой команды и откликом камеры ("+a["frames"]+
                     " кадров) составил "+brief(a)+", со сменой команды вблизи контакта лапы ("+b["frames"]+
                     " кадров) — "+brief(b)+". Это дополнительные группы, интервалы приведены без поправки на множественные сравнения.</p>")
    sheet("Какая часть выигрыша проявилась при включении самого сигнала?",intro+table+ending)


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("stage",type=int,choices=(1,2,3))
    stage=p.parse_args().stage
    print(measure(stage))
    subgroups(stage)
