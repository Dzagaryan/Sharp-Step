from pathlib import Path
import json,math
import numpy as np
from scipy.stats import t as student_t
R=Path(__file__).resolve().parent;LIVE=R.parent/'north-star-mixed-material-phase-confirm-v1'
def read(x):return json.loads(x.read_text())
def val(a,key):
    return a['stages']['primary']['arms']
def fmt(x,k=3):return '—' if x is None else f'{x:.{k}f}'
def main():
    assert (LIVE/'station-released-utc.txt').is_file()
    D=read(LIVE/'design.json');assert len(D['assignments'])==80
    cases=[read(p) for p in sorted((R/'pairs').glob('*.json'))];assert len(cases)==40
    states={x['clip_id']:x for x in D['clips']}
    assert {tuple(k[:2]) for k in D['assignments']}=={(x['rid'],x['kind']) for x in cases}
    rows=[];by={}
    for x in cases:
        key=x['rid'];s=states[key];st=x['stages']['primary'];q=x['photo'];pr=x['identical_prefix_frames'];z=dict(route=key,kind=x['kind'],phase=s['phase_tick'],prefix=pr,
          first_pose_change=x['first_pose_divergence_s'],first_body_change=x['first_distinct_body_tick'],**st['coverage'])
        for a in ('P0','M0'):
            p=q[a];t=st['arms'][a]['post']
            z[a]=dict(epe=t['epe']['window_mean'],ret=t['retention']['window_mean'],loss_epe=t['all_epe']['window_mean'],full=p['primary']['post']['full'],crop=p['primary']['post']['crop8'],
                      used=p['motor_received'],motor_windows=p['full_motor_windows'])
            if pr:assert q['P0']['equal_prefix']==q['M0']['equal_prefix']
        rows.append(z);by.setdefault(key,[]).append(z)
    def interval(xs):
        if not xs:return dict(mean=None,ci95=None,n=0)
        m=float(np.mean(xs));w=float(student_t.ppf(.975,len(xs)-1)*np.std(xs,ddof=1)/math.sqrt(len(xs))) if len(xs)>1 else None
        return dict(n=len(xs),mean=m,ci95=None if w is None else [m-w,m+w])
    stats={}
    for scope in ('all','sign','sham','red','green'):
        f=lambda x:scope=='all' or (x['kind']!='none' if scope=='sign' else x['kind']=='none' if scope=='sham' else x['kind']==scope)
        st={}
        for metric,sgn in [('epe',-1),('ret',1),('loss_epe',-1),('full',1),('crop',1)]:
            vals=[]
            for k,group in sorted(by.items()):
                vv=[(x['M0'][metric]-x['P0'][metric])*sgn for x in group if f(x) and x['M0'][metric] is not None and x['P0'][metric] is not None]
                required=2 if scope=='all' else 1
                if len(vv)==required:vals.append(float(np.mean(vv)))
            st[metric]=interval(vals)
        stats[scope]=st
    cv={k:sum(x[k] for x in rows) for k in ('initial','common_visible','common_sharp','supported_windows','windows','prefix')}
    cv.update({a:{k:sum(x[a][k] for x in rows) for k in ('used','motor_windows')} for a in ('P0','M0')})
    (R/'results.json').write_text(json.dumps(dict(cases=rows,scopes=stats,coverage=cv),allow_nan=False,indent=2)+'\n')
    z=stats['all'];w=z['epe'];f=z['full'];crop=z['crop']
    lines=['# Оптическое качество на двадцати равномерно распределённых фазах','',
        f"При замене чистого распознавателя P0 распознавателем смешанного цвета M0 парное улучшение угловой ошибки составило {fmt(w['mean'],5)} px192 с описательным 95% интервалом [{fmt(w['ci95'][0],5)}; {fmt(w['ci95'][1],5)}]. Полный/crop8 PSNR изменились на {fmt(f['mean'],4)}/{fmt(crop['mean'],4)} дБ. Учитывались 20 заранее назначенных внешних событий, 20 парных контрольных материалов, закрытые до считывания оптики 80 нативных запусков. [Регистрация](REGISTRATION.md)",'',
        f"На {cv['common_sharp']} одних и тех же ближних стационарных ориентирах в {cv['supported_windows']}/{cv['windows']} парных 12-кадровых окон подтверждены эталонные соответствия у обеих камер. В {cv['prefix']} префиксных парах кадров собственные позы, RAW, Photon и резкий эталон совпали до первого механического расхождения. Мотор получил {cv['P0']['used']}/2880 кадров P0 и {cv['M0']['used']}/2880 M0; все 12 изображений были физически использованы в {cv['P0']['motor_windows']}/200 и {cv['M0']['motor_windows']}/200 основных окон соответствующей головы. Оптическое видео включает все снимки. [Полные знаменатели](results.json)",'',
        '| Назначение | Независимые старты | M0 выигрыш EPE, px192 | Удержание M0−P0, п.п. | Полный / crop8 PSNR, дБ |','|---|---:|---:|---:|---:|']
    for k,v in stats.items():
        e=v['epe'];ret=v['ret'];lines.append(f"| {k} | {e['n']} | {fmt(e['mean'],5)} | {fmt(100*ret['mean'],3)} | {fmt(v['full']['mean'],4)} / {fmt(v['crop']['mean'],4)} |")
    lines+=['','Плюс означает улучшение для M0. Оба материала одного физического состояния объединены перед оценкой интервала; для sign/sham одно состояние даёт одну пару, для red/green отбирается соответствующее назначение. Для EPE оставляем состояние с ненулевым пересечением во всех требуемых материалах. Каждое основное непересекающееся окно получает равный вес, в JSON также опубликованы поточечные оценки. Угловая шкала эквивалентна прежнему пикселю на ширине 192; исходный размер 384×216. Разный расчёт детектора может поменять моторный такт и собственную физическую траекторию. На совпадающем механическом префиксе обеим публикациям предъявлены одни и те же фотоны. [Покадровая физика и исходы](../north-star-mixed-material-phase-confirm-v1/REGISTRATION.md) · [Повтор расчёта](reproduce.sh)']
    (R/'README.md').write_text('\n'.join(lines)+'\n')
if __name__=='__main__':main()
