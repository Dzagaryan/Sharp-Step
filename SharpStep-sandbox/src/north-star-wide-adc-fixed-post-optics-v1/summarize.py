import argparse,json,sys
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation,Slerp
H=Path(__file__).resolve().parent;N=H.parent/'north-star-wide-adc-fixed-post-dev-v1';P=H.parent/'north-star-wide-adc-phase-optics-dev-v1'
sys.path.insert(0,str(P));from score import make
def rd(p):return json.loads(p.read_text())
def save(p,v):p.write_text(json.dumps(v,indent=2,allow_nan=False)+'\n')
def prefix(a,b):
    equal=(a==b).reshape(len(a),-1).all(1);idx=np.flatnonzero(~equal);return dict(equal_count=int(equal.sum()),equal_prefix=int(idx[0]) if len(idx) else len(a),all_equal=np.flatnonzero(equal).tolist())
def load_case(name):
    p=N/'cases'/name
    with np.load(p/'physics/trajectory.npz') as z:
        t=z['time_s'];pos=z['camera_position_m'][0];q=z['camera_orientation_wxyz'][0]
    with np.load(p/'physical-target.npz') as z:mt=z['time_s'];tar=z['measured_xyz']
    with np.load(p/'vision/frames.npz') as z:ts=z['subframe_s'];raw=z['raw'];post=z['enhanced']
    s=ts.ravel();ip=lambda time,data:np.stack([np.interp(s,time,col) for col in data.T],axis=1).reshape(72,24,-1)
    rot=Slerp(t,Rotation.from_quat(q[:,[1,2,3,0]]))(s).as_matrix().reshape(72,24,9)
    with np.load(p/'actors.npz') as a:act=a['raw_actor'];joint=a['joint_target'];body=a['body_request']
    ev=rd(p/'events.json');levels=np.array([v['levels'] for v in ev['frames']]);mat=rd(p/'material-witness.json')
    c=(ts>=mat['native_s']-1e-12).astype(int)
    assert np.array_equal(mat['after_rgb'],[225,35,35])
    return dict(optics=np.concatenate([ip(t,pos),rot,ip(mt,tar),ts[:,:,None],levels[:,:,None],c[:,:,None]],-1),post=post,raw=raw,act=act,joint=joint,body=body)
def main(out):
    allrows={};pre={};report=['# Восемь нативных траекторий при фиксированной GS8 и общей нулевой фазе',
     'Подвижный Go2 проходит 01 и 04 с физическим красным материалом. Для S и C сравниваем эталонный и ускоренный код восстановления одинакового полного RGB и регистрируем фактический расход геометрического пути после управления. В свойствах пары содержатся одни и те же архивно назначенные ближние мировые точки. [Регистрация](REGISTRATION.md)',
     '| Старт, сравнение | Кандидаты → общая видимость → общие резкие треки | Камера | Условный EPE RAW / Photon, px192 | Удержание POST | EPE от всех исходных с потерями | PSNR POST full / crop8 по 72 кадрам | Реальные ACK / 72 |','|---|---:|---|---:|---:|---:|---:|---:|']
    for route in ['anticipate-01','anticipate-04']:
        keys=['S-ref0','S-opt0','C-ref0','C-opt0']
        rec={k:rd(out/'records'/f'{route}-red-{k}.json') for k in keys};p={k:load_case(route+'-red-'+k) for k in keys}
        allrows[route]={};pre[route]={}
        for label,arms in [('S',keys[:2]),('C',keys[2:]),('all',keys)]:
            v=make({a:rec[a] for a in arms});allrows[route][label]=v;q=v['primary']
            for a in arms:
                assert q['arms'][a]['own']==q['arms'][a]['common']
                m=q['arms'][a]['common'];r=m['post'];y=v['photo'][a]['common']['post']
                report.append(f"| {route} {label} | {q['initial']} → {q['common_geometry']} → {q['common_sharp']} | {a} | {m['raw']['epe']['window_mean']:.3f} / {r['epe']['window_mean']:.3f} | {r['retention']['window_mean']:.3f} | {r['all_epe']['window_mean']:.3f} | {y['full']['all72']:.2f} / {y['crop8']['all72']:.2f} | {len(v['actual_motor'][a])} |")
            if label!='all':
                x,y=[p[a] for a in arms]
                matches={key:prefix(x[key],y[key]) for key in x}
                common=set(matches['optics']['all_equal']);assert common<=set(matches['raw']['all_equal']) and common<=set(matches['post']['all_equal'])
                pre[route][label]=matches
    report+=['## Где заканчивается один и тот же физический путь',
             '| Старт, контроллер | Экспозиции с равными 24 оптическими позами и светом | Из них RAW и POST равны | Длина одинакового моторного префикса из 124 | Длина одинакового видеопрефикса из 72 |','|---|---:|---:|---:|---:|']
    for route,rows in pre.items():
        for k,v in rows.items():
            n=v['optics']['equal_count'];report.append(f"| {route} {k} | {n} | {n} | {v['act']['equal_prefix']} | {v['post']['equal_prefix']} |")
    report+=['Сравнение RAW срабатывает по реальным байтам, парный геометрический префикс включает 24 позиции/ориентации камеры, положение цели, временные метки, свет и состояние материала. Равенство поля входного RAW после расхождения не предполагается. Изменение качества на собственных нативных путях может включать реакцию мотора на разное время публикации. Команда нативного опыта перепроверяет оптический оператор отдельно на каждом фактически полученном RAW. На двух открытых стартах условная точность остаётся описательной.',
             '[Покрытие, оба RGB и каждое окно](pairs.json) · [Все фазовые позы и RGB, соответствие по кадрам](prefix.json) · [Нативный опыт](../north-star-wide-adc-fixed-post-dev-v1/REGISTRATION.md)']
    (out/'README.md').write_text('\n\n'.join(report).replace('|\n\n|','|\n|')+'\n');save(out/'pairs.json',allrows);save(out/'prefix.json',pre)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,default=H);a=p.parse_args();main(a.out)
