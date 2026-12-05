"""Regenerate the numerical tables of the report from all assigned worlds."""
import json
from pathlib import Path
HERE=Path(__file__).resolve().parent
def read(name): return json.loads((HERE/name).read_text())
def n(x,d=2):return f'{x:.{d}f}'.replace('.',',')
def ci(row,d):return f"{n(row['gain'],d)} [{n(row['ci'][0],d)}; {n(row['ci'][1],d)}]"
def main():
    p=read('test-results.json');f=read('test-fallback.json');m=read('mechanism-results.json');pat=read('test-patterns.json')
    lines=['# Подтверждение на 30 новых мирах','',
    '| Свет | Ориентиры | Сеть, градусы / мм | Валидно из 60 | Выигрыш угла [95% ДИ], ° | Выигрыш переноса [95% ДИ], мм | Сильнейшие классические методы, угол / перенос |',
    '|---:|---|---:|---:|---:|---:|---|']
    for l,b in p.items():
        candidate=f'{12 if l=="1000" else 20}-motion'
        for po,v in b.items():
            q=v['comparisons']['strongest_classical'];a=v['absolute'][candidate]
            lines.append('| '+' | '.join([l,{'own':'свои','fixed':'общие GS8'}[po],n(a['assigned_capped'][0],3)+' / '+n(a['assigned_capped'][1]),str(a['valid']),ci(q['rotation_deg'],3),ci(q['translation_mm'],2),q['rotation_deg']['control']+' / '+q['translation_mm']['control']])+' |')
    lines+=['','| 50 электронов, свои ориентиры | Валидно из 60 | Среднее с отказами, ° / мм | Среднее только по валидным, ° / мм | Медиана рождённых ориентиров / инлайеров |','|---|---:|---:|---:|---:|']
    a=p['50']['own']['absolute'];cs=p['50']['own']['comparisons']['strongest_classical']
    controls=[cs[k]['control'] for k in ('rotation_deg','translation_mm')]
    for k in dict.fromkeys(['20-motion','20-video','20-rgb','20-task','20-single','20-bm3d','20-bm3d_four',*controls,'sharp','hold']):
        t=a[k];z=t['assigned_capped'];v=t['conditional_uncapped']
        lines.append(f"| {k} | {t['valid']} | {n(z[0],3)} / {n(z[1])} | {n(v[0],3)} / {n(v[1])} | {n(t['init_median'],0)} / {n(t['inliers_median'],0)} |")
    lines+=['','| Выигрыш motion к классике при отказе PnP, 50 e− | Угол, ° [ДИ] | Перенос, мм [ДИ] |','|---|---:|---:|']
    fb=f['50']['own']
    for k,title in [('imu_fallback_uncapped','Доступный gyro + нулевой перенос, ошибки без ограничения'),('cap5_100','Ограничение 5° / 100 мм'),('cap15_250','Первичное 15° / 250 мм'),('cap30_500','Ограничение 30° / 500 мм')]:
        r=fb[k];lines.append(f"| {title} | {ci(r['rotation_deg'],3)} | {ci(r['translation_mm'],2)} |")
    lines+=['','| Диагностические реконструкции на одних и тех же пригодных истинных поверхностях, 50 e− | Поддержка, медиана точек | Погрешность глубины, медиана % | Ошибка соответствия, медиана px192 | Измеренные глубины и соответствия, ° / мм | Истинная глубина, измеренное соответствие, ° / мм | Измеренная глубина, истинное соответствие, ° / мм |','|---|---:|---:|---:|---:|---:|---:|']
    for k,s in m.items():
        v=[]
        for c in ('measured','depth','endpoint'):
            a,b=s[c]['mean_world_cond'];v.append(n(a,3)+' / '+n(b))
        lines.append('| '+' | '.join([k,n(s['support'],0),n(s['depth_median_percent']),n(s['endpoint_median_px192'],3),*v])+' |')
    lines+=['','Все интервалы построены по 30 назначениям. В последней таблице показано среднее по мирам с валидным решением данной диагностической реконструкции; численность каждой ячейки зафиксирована в mechanism-results.json.']
    (HERE/'TABLES.md').write_text('\n'.join(lines)+'\n')
if __name__=='__main__':main()
