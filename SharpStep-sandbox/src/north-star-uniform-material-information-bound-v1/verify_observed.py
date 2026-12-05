from pathlib import Path
import json,math
from scipy.stats import t
R=Path(__file__).resolve().parent;RUN=R.parent/'north-star-mixed-material-phase-confirm-v1'
a=json.loads((R/'observed.json').read_text());other=json.loads((RUN/'results.json').read_text());assert len(other['pairs'])==20
for x,y in zip(a['rows'],other['pairs'],strict=True):
    assert x['phase']==y['phase_tick'] and abs(x['gain_ms']-y['primary_gain_ms'])<1e-7
    assert (x['mixed']==(y['mixed_frame'] is not None)) and y['color']==x['sign']
v=[x['gain_ms'] for x in a['rows']];m=sum(v)/20
sd=math.sqrt(sum((u-m)**2 for u in v)/19);delta=t.ppf(.975,19)*sd/math.sqrt(20)
assert all(abs(a-b)<1e-7 for a,b in zip((m-delta,m+delta),other['primary']['interval95']))
out={'n':20,'paired_mean_ms':m,'interval95_ms':[m-delta,m+delta],'all_phases_match_original_author':True,'registered_confirmatory_gate':other['confirmatory_gate']}
(R/'comparison-verification.json').write_text(json.dumps(out,indent=2)+'\n')
(R/'STATISTICAL_CHECK.md').write_text(f"# Независимая сверка интервала\n\nЧисленные парные эффекты и признаки смешанного затвора совпали с основным анализом на всех 20 состояниях и фазах. Среднее {m:.2f} мс; заранее заявленный двусторонний маршрутный 95% t-интервал [{m-delta:.2f}; {m+delta:.2f}] мс. Нижняя граница не превышает ноль, значит проспективный критерий подтверждения положительного среднего эффекта не выполнен. Физическая идентификация пяти информативных фаз при этом верна для каждого случая. [Основной анализ](../north-star-mixed-material-phase-confirm-v1/results.json) · [Прогноз до открытия](README.md)\n")
