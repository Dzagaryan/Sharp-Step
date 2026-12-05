import json
from pathlib import Path
here=Path(__file__).resolve().parent
def read(n):return json.loads((here/n).read_text())
def n(x,p=2):return f'{x:.{p}f}'.replace('.',',')
def ci(x,p=2):return n(x['gain'],p)+' ['+n(x['ci'][0],p)+'; '+n(x['ci'][1],p)+']'
def main():
    q=read('fresh-results.json');s=read('fresh-spatial.json');eff=read('fresh-effects.json');pace=read('paced-results.json')
    lines=['# Независимые результаты и стоимость','', '| Метод | Правых экспозиций | Валидных / 120 | Средняя ошибка выборки, ° / мм | Средняя ошибка валидных, ° / мм | Одинаковый gyro-fallback, ° / мм |','|---|---:|---:|---:|---:|---:|']
    for k in ('20-single/orb/lk/direct','20-bm3d_four/orb/lk/direct','12-recursive/orb/lk/direct','20-motion/orb/lk/direct','20-motion/orb/support/direct','20-bm3d_four/orb/support/direct','20-single/orb/lk/chain','20-single/grid/lk/direct','20-single/grid/lk/chain','20-bm3d_four/grid/lk/chain','20-video/grid/lk/chain','20-motion/grid/lk/chain','sharp/grid/lk/chain'):
        a=q['absolute'][k];x=a['assigned'];u=a['uncapped_valid'];nr=1 if k.endswith('/direct') else 2
        lines.append(f"| {k} | {nr} | {a['valid']} | {n(x[0],3)} / {n(x[1])} | {n(u[0],3)} / {n(u[1])} | {n(x[3],3)} / {n(x[4])} |")
    lines+=['','| Контраст | Угол выигрыша [95% ДИ], ° | Перенос выигрыша [95% ДИ], мм |','|---|---:|---:|']
    for k,title in [('one_right_ORB_LK','Кандидат против старых классических с одной правой экспозицией'),('two_right_ORB_LK','Кандидат против старых классических с бюджетом двух правых'),('support_motion','Архивная аффинная поддержка против LK на motion'),('support_classic','Тот же трекер на temporal BM3D'),('matched_motion_vs_video','Motion против video при том же новом фронтенде'),('matched_motion_vs_classic','Motion против BM3D при том же новом фронтенде')]:
        a=q['comparisons'][k]['metrics'];lines.append(f"| {title} | {ci(a['rotation_deg'],3)} | {ci(a['translation_mm'])} |")
    for k,title in [('stereo_support_same_rights','Стереоинициализация при двух правых и том же Photon'),('stereo_support_one_right','Стереоинициализация при одном правом и том же Photon'),('one_extra_right_after_grid','Вторая правая экспозиция после усиления стереоинициализации'),('motion_vs_single_matched','Замена Photon на motion при той же геометрии')]:
        e=eff[k];c=[{'gain':e['gains'][j],'ci':[e['ci'][i][j] for i in (0,1)]} for j in (0,1)];lines.append(f"| {title} | {ci(c[0],3)} | {ci(c[1])} |")
    for k,title in [('strong_global','Сильнейший обычный глобальный Shi–Tomasi + SGBM'),('tile_all','Тот же стереопул целиком без пространственных квот'),('tile_top','То же число из того же пула по глобальному отклику')]:
        a=s['paired'][k];lines.append(f"| Кандидат против контроля «{title}» | {ci(a[0],3)} | {ci(a[1])} |")
    lines+=['','| Строго последовательная реализация, один CPU | p50 / p95 обработки всех тактов, мс | p95 при стереоинициализации, мс | p95 конца от доступности RAW, мс | Все стадии в пределах 33,33 мс от доступности RAW | Все стадии в пределах 33,33 мс от модельного центра GS20 |','|---|---:|---:|---:|---:|---:|']
    for k,v in pace['summary'].items():
        t=v['all'];i=v['keyframes'];e=v['endpoints']
        lines.append(f"| {k} | {n(t['compute_ms'][0])} / {n(t['compute_ms'][1])} | {n(i['compute_ms'][1])} | {n(e['age_after_raw_ready_ms'][1])} | {t['within_33ms_from_ready']}/{t['n']} | {t['within_33ms_from_modeled_center']}/{t['n']} |")
    (here/'TABLES.md').write_text('\n'.join(lines)+'\n')
if __name__=='__main__':main()
