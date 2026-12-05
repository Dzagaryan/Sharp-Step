"""Design sensitivity for three paired routes, separate from descriptive outcome scoring."""
import json
from pathlib import Path
from math import sqrt
from scipy.optimize import brentq
from scipy.stats import nct,t

root=Path(__file__).resolve().parent
n=3
df=n-1
critical=t.ppf(.95,df)
def power(d):
    return float(nct.sf(critical,df,sqrt(n)*d))

d80=brentq(lambda d:power(d)-.80,0,20)
out=dict(n_paired=n,alpha_one_sided=.05,assumptions="Gaussian iid route-pair changes, known design assumption for SD; paired t with estimated variance; no multiplicity correction; no distribution-free positive claim",
         minimum_one_sided_p_for_three_exact_sign_flips=.125,
         prior_paired_epe_sd_px=.046,hypothetical_power_true_gain_020=power(.02/.046),
         hypothetical_power_true_gain_024=power(.024/.046),standardized_effect_needed_for_80pct=d80,
         min_true_effect_for_80pct_if_sd_046_px=.046*d80,
         max_latency_sd_for_80pct_if_true_gain_5ms=5/d80)
(root/"power.json").write_text(json.dumps(out,indent=2)+"\n")
description=f"""# Какие эффекты способны увидеть три маршрутные пары

Все 108 кадров на вход участвуют в вычислении p95. Внешняя единица репликации — независимый маршрут, их всего три. Для точного одностороннего парного теста перестановкой двух способов внутри каждого маршрута доступны восемь раскладок. Даже одинаковый знак в трёх парах даёт минимальный p=1/8=0,125.

При планировочном допущении о нормальных независимых парных изменениях и их SD 0,046 px односторонний парный t-тест при α=0,05 дал бы мощность {100*out['hypothetical_power_true_gain_020']:.1f}% для истинного выигрыша 0,020 px и {100*out['hypothetical_power_true_gain_024']:.1f}% при выигрыше 0,024 px. Значение SD взято из прежнего расчёта на длинных маршрутах. Дисперсию на этих коротких маршрутах оно задаёт лишь в порядке иллюстрации.

Для мощности 80% при трёх маршрутах нужен истинный эффект {d80:.3f} маршрутных SD. Это около {out['min_true_effect_for_80pct_if_sd_046_px']:.3f} px при указанном допущении или SD максимум {out['max_latency_sd_for_80pct_if_true_gain_5ms']:.2f} мс для обнаружения истинного временного выигрыша 5 мс. Поэтому отдельные отношения на трёх seed определяют пригодность реализации и размер наблюдаемого выигрыша, а переносимость оценивается отдельной серией. Числа рассчитаны до новых физических запусков. [Предыдущий расчёт дисперсии](../north-star-sustained-live-v1/replication-design.md).
"""
(root/"POWER.md").write_text(description)
