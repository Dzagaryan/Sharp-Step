"""Rebuild all event times from delivered pixels, motor requests, and the physical event."""
import json
from pathlib import Path

import numpy as np
from scipy.stats import beta, binomtest, t


HERE = Path(__file__).resolve().parent
NATIVE = HERE.parent / "north-star-mixed-material-phase-confirm-v1"


def read(path):
    return json.loads(path.read_text())


def event(path):
    witness = read(path/"material-witness.json")
    stamp = witness["native_s"]
    log = read(path/"events.json")
    first = next((act for act in log["acts"] if act["signal_active"]),None)
    if first is None:
        return None
    i,k = first["selected"],first["tick"]
    with np.load(path/"vision/frames.npz") as z:
        n = int(np.sum(z["subframe_s"][i]>=stamp-1e-12))
    sign = first["signal_sign"]
    with np.load(path/"actors.npz") as z:
        desired = .3 if sign=="green" else -.3
        assert np.isclose(z["body_request"][k,2],desired)
    return dict(tick=k,frame=i,color=sign,new_samples=n,latency_ms=round((k/50-stamp)*1000,8))


def lower_binomial(k,n):
    return 0.0 if k==0 else float(beta.ppf(.05,k,n-k+1))


def upper_binomial(k,n):
    return 1.0 if k==n else float(beta.ppf(.95,k+1,n-k))


def main():
    assert (NATIVE/"station-released-utc.txt").exists()
    official = read(NATIVE/"results.json")
    samples = {}
    for path in sorted((NATIVE/"cases").iterdir()):
        route,color,arm = path.name.rsplit("-",2)
        samples.setdefault(route,{}).setdefault(color,{})[arm] = event(path)
    assert len(samples)==20 and sum(len(arms) for r in samples.values() for arms in r.values())==80
    gains,flags,rows = [],{"P0":[0,0],"M0":[0,0]},[]
    for route,records in samples.items():
        color, = set(records)-{"none"}
        success,sham,times = [],[],[]
        for arm in ("P0","M0"):
            seen = records[color][arm]
            valid = bool(seen and seen["color"]==color and seen["new_samples"]>0 and 0<=seen["latency_ms"]<=300)
            false_sham = records["none"][arm] is not None
            flags[arm][0] += valid
            flags[arm][1] += false_sham
            times.append(seen["latency_ms"] if valid else 300.0)
            success.append(valid)
            sham.append(false_sham)
        gains.append(times[0]-times[1])
        rows.append(dict(route=route,color=color,capped_ms=times,correct=success,false_sham=sham,
                         gain_ms=gains[-1]))
    x = np.array(gains)
    delta = x.std(ddof=1)*t.ppf(.975,len(x)-1)/np.sqrt(len(x))
    interval = [x.mean()-delta,x.mean()+delta]
    np.testing.assert_allclose([x.mean(),*interval],[official["primary"]["mean"],*official["primary"]["interval95"]],
                               atol=1e-8,rtol=0)
    wins,losses = int((x>0).sum()),int((x<0).sum())
    loo = (x.sum()-x)/(len(x)-1)
    margins = {arm:dict(correct=k,lower95_success=lower_binomial(k,20),
                        false_sham=f,upper95_false=upper_binomial(f,20)) for arm,(k,f) in flags.items()}
    report = dict(source="physical color witness, received frame subexposures, latched motor signal and body request",
        states=20,events=40,sham=40,mean_ms=x.mean(),interval95_ms=interval,gate=official["confirmatory_gate"],
        wins=wins,ties=len(x)-wins-losses,losses=losses,
        two_sided_sign_p=binomtest(wins,wins+losses,.5).pvalue if wins+losses else 1.,
        leave_one_state_out_range_ms=[loo.min(),loo.max()],by_arm=margins,rows=rows)
    (HERE/"results.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
    lines = ["# Точность вывода о первом правильном действии","",
        f'На 20 новых состояниях средний парный выигрыш составил {x.mean():.2f} мс, 95%-й интервал [{interval[0]:.2f}, {interval[1]:.2f}]. Повторный расчёт из журналов мировой сцены, полученных кадров и реальных команд мотору воспроизвёл основной отчёт. При последовательном исключении одного маршрута среднее менялось от {loo.min():.2f} до {loo.max():.2f} мс.',
        "", f'Более раннее правильное действие у смешанного обнаружения зарегистрировано на {wins} стартах, у исходного на {losses}. Ничьих {len(x)-wins-losses}. Дополнительный двусторонний точный тест знаков на различающихся парах даёт p={report["two_sided_sign_p"]:.4f}. Он оценивает баланс направлений, величина среднего выигрыша проверяется первичным критерием.',
        "", "| Детектор | Правильно из 20 | Нижняя односторонняя граница 95% | Ложные при неизменном сигнале из 20 | Верхняя граница 95% |",
        "|---|---:|---:|---:|---:|"]
    for arm,v in margins.items():
        lines.append(f'| {arm} | {v["correct"]} | {100*v["lower95_success"]:.2f}% | {v["false_sham"]} | {100*v["upper95_false"]:.2f}% |')
    lines += ["","Эти числа относятся к первой реакции на одно реальное событие или к контрольному проезду. Время последней допустимой коррекции каждого кадра здесь не измерялось.",
        "", "[Предварительные правила](REGISTRATION.md) · [Проверка каждой пары](results.json) · [Основная проспективная серия](../north-star-mixed-material-phase-confirm-v1/README.md)"]
    (HERE/"README.md").write_text("\n".join(lines)+"\n")


if __name__=="__main__":
    main()
