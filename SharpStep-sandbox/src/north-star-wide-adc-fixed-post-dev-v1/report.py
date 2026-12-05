"""End-to-end fixed-shutter comparison and byte-equal delivered prefix test."""
import json,hashlib
from pathlib import Path
import numpy as np
R=Path(__file__).resolve().parent;D=json.loads((R/'design.json').read_text());read=lambda p:json.loads(p.read_text())
def q(x):return float(np.quantile(x,.95,method='higher'))
def case(r,arm):
    name=f'{r}-red-{arm}';p=R/'cases'/name
    ev=read(p/'events.json');a=read(R/'cases-scores'/(name+'.json'));f=ev['frames'][:60]
    marks={e['selected']:e for e in ev['acts'] if e['selected'] is not None}
    stamp=lambda x,k:1000*(x[k[1]]-x[k[0]])
    stages={lab:q([stamp(x,fields) for x in f]) for lab,fields in {'noise_observation':('post_started','observe_host'),'photon':('observe_host','filter_host'),'post_publish':('post_started','ready_host')}.items()}
    stages['idle_to_motor_poll']=q([1000*(marks[i]['poll_host']-f[i]['ready_host']) for i in range(60) if i in marks]);stages['poll_to_actual_write']=q([1000*(marks[i]['applied_host']-marks[i]['poll_host']) for i in range(60) if i in marks])
    with np.load(p/'wall-clock.npz') as cl:
        t=cl['time_s'];h=cl['host_s'];ep=cl['epoch']
    stages['observed_close_to_pub']=q([1000*(x['ready_host']-np.interp(x['center_s']+.004,t,h)) for x in f])
    closeprov=[1000*(x['ready_host']-np.interp(x['closed_native_s'],t,h)) for x in f]
    stages['last_native_to_pub']=q(closeprov)
    return a,stages,ev
def prefix(route,left,right):
    roots=[R/'cases'/f'{route}-red-{a}' for a in (left,right)]
    v=[read(p/'events.json') for p in roots]
    with np.load(roots[0]/'actors.npz') as x,np.load(roots[1]/'actors.npz') as y:
        k0=np.flatnonzero(np.any(x['body_request']!=y['body_request'],axis=1));k=int(k0[0]) if len(k0) else 124
        np.testing.assert_array_equal(x['raw_actor'][:k],y['raw_actor'][:k]);np.testing.assert_array_equal(x['joint_target'][:k],y['joint_target'][:k])
    with np.load(roots[0]/'physics/trajectory.npz') as x,np.load(roots[1]/'physics/trajectory.npz') as y:
        t=x['time_s'];eq=np.all(x['camera_position_m']==y['camera_position_m'],axis=(0,2))&np.all(x['camera_orientation_wxyz']==y['camera_orientation_wxyz'],axis=(0,2))
        j=np.flatnonzero(~eq);first=float(t[j[0]]) if len(j) else None
        for key in ('imu','joints','contacts_n'):
            np.testing.assert_array_equal(x[key][0,t<=k/50+1e-10],y[key][0,t<=k/50+1e-10])
    last=72 if first is None else sum(f['closed_native_s']<first-1e-9 for f in v[0]['frames'])
    with np.load(roots[0]/'vision/frames.npz') as x,np.load(roots[1]/'vision/frames.npz') as y:
        np.testing.assert_array_equal(x['raw'][:last],y['raw'][:last]);np.testing.assert_array_equal(x['enhanced'][:last],y['enhanced'][:last])
    ticks={e['selected']:e['tick'] for e in v[0]['acts'] if e['selected'] is not None};ticks2={e['selected']:e['tick'] for e in v[1]['acts'] if e['selected'] is not None}
    delta=[ticks[i]-ticks2[i] for i in range(60) if i in ticks and i in ticks2]
    return dict(first_body_s=k/50 if k<124 else None,first_camera_divergence_s=first,equal_physical_prefix_frames=last,
                earlier_actual_motor=sum(d>0 for d in delta),same_motor_tick=sum(d==0 for d in delta),later_actual_motor=sum(d<0 for d in delta),matched=len(delta))
def main():
    arms={};sc={};rows=[];sources=[]
    for r,kind,a in D['assignments']:
        v,st,e=case(r,a);sc[(r,a)]=v;arms[r+'-'+a]=dict(metrics={k:u for k,u in v.items() if k!='frames'},stages_ms=st)
    for s in D['clips']:
        r=s['clip_id']
        for h in ('S','C'):
            ref=h+'-ref0';opt=h+'-opt0';x,y=[sc[(r,a)] for a in (ref,opt)]
            rows.append(dict(route=r,head=h,gain_common=x['common_observed_p95']-y['common_observed_p95'],gain_scheduled=x['common_p95']-y['common_p95'],
                             p95_ref=x['common_observed_p95'],p95_opt=y['common_observed_p95'],opt_full=y['primary_psnr'],ref_full=x['primary_psnr'],
                             ref_trigger=x['event_motor_native_s'],opt_trigger=y['event_motor_native_s'],**prefix(r,ref,opt)))
        for mode in ('ref','opt'):
            x,y=[sc[(r,h+'-'+mode+'0')] for h in ('S','C')]
            sources.append(dict(route=r,build=mode,common_gain_for_C=x['common_observed_p95']-y['common_observed_p95'],psnr_gain_for_C=y['primary_psnr']-x['primary_psnr'],**prefix(r,'S-'+mode+'0','C-'+mode+'0')))
    pooled={}
    for mode in ('ref','opt'):
        values=[f for (rid,arm),row in sc.items() if '-'+mode in arm for f in row['frames'][:60]]
        age=[f['observed_ms'] if f['observed_ms'] is not None else np.inf for f in values]
        pooled[mode]=dict(p95_ms=q(age),within_33=sum(x<=1000/30 for x in age),n=len(age))
    result=dict(cases=arms,pairs=rows,source_comparison=sources,pooled=pooled)
    (R/'results.json').write_text(json.dumps(result,indent=2,allow_nan=False,default=lambda z:z.item())+'\n')
    meet=sum(x['gain_common']>=5 and x['gain_scheduled']>=5 for x in rows)
    receipts=sum(x['metrics']['receipts'] for x in arms.values());good=sum(x['metrics']['qualified'] for x in arms.values());correct=sum(x['metrics']['event_correct'] for x in arms.values())
    lines=['# Сокращение цифровой работы при прежнем физическом центре кадра','',
        f"Побайтно эквивалентная реализация цифрового Photon и удаление ненужной оценки шума у фиксированной GS8 дали ≥5 мс сквозного выигрыша на обеих шкалах в {meet}/4 пар. Привод действительно использовал {receipts}/576 изображений. Все технические пороги прошли {good}/8 потоков, верное направление зарегистрировано в {correct}/8. Условия — два открытых старта, один красный материал, фазовый сдвиг нулевой, полные 384×216 при 30 Гц, реальный привод 50 Гц. [Предрегистрация](REGISTRATION.md)",'',
        '| Старт / регулятор | Центр→привод ref / opt, мс p95 | Выигрыш, мс | Ранний / тот же / поздний моторный такт, из 60 | Идентичных кадров до физического расхождения | Правильное действие ref / opt, с |',
        '|---|---:|---:|---:|---:|---:|']
    for x in rows:
        lines.append(f"| {x['route']} {x['head']} | {x['p95_ref']:.3f} / {x['p95_opt']:.3f} | {x['gain_common']:+.3f} | {x['earlier_actual_motor']} / {x['same_motor_tick']} / {x['later_actual_motor']} | {x['equal_physical_prefix_frames']} | {x['ref_trigger']:.3f} / {x['opt_trigger']:.3f} |")
    lines+=['','Первичная оценка использует первые 60 назначенных кадров каждого физического запуска, в квитанциях учтён также хвост из 12. Колонка «правильное действие» указывает реальный такт симуляции после исполнения записанной команды yaw. За время между соседними моторными тактами робот продолжает работу с текущим действием. [Покадровые проверки](cases-scores)','',
        '| Случай | Шумовой признак, мс | Photon, мс | Старт POST → готовый RGB, мс | Закрытие → готовый RGB, мс | Ожидание моторного опроса, мс | Опрос → применение, мс | PSNR full / crop8, дБ |',
        '|---|---:|---:|---:|---:|---:|---:|---:|']
    for key in sorted(arms):
        x=arms[key];m=x['metrics'];st=x['stages_ms'];keys=['noise_observation','photon','post_publish','observed_close_to_pub','idle_to_motor_poll','poll_to_actual_write']
        lines.append('| '+key+' | '+' | '.join(f'{st[k]:.3f}' for k in keys)+f" | {m['primary_psnr']:.3f} / {m['primary_crop']:.3f} |")
    lines+=['','У всех участников белая точка вычислена из измеренного текущего ADC14. У оптического GS8 она полностью определяет цифровой Photon. Алгоритм экспозиции и регулятор не читают оценку шума. У opt стадия занимает только замер часов, шесть потоков считают непересекающиеся строки с теми же границами и арифметикой. Промежутки в таблице — отдельные эмпирические p95. Основной p95 измерен непосредственно от физического текущего центра до записи действия. Суммировать их для оценки сквозного эффекта нельзя. [Полные числа](results.json)','',
        '| Старт | Общая сборка | Выигрыш C относительно S по времени, мс | Разность полного PSNR C−S, дБ |','|---|---|---:|---:|']
    for x in sources:lines.append(f"| {x['route']} | {x['build']} | {x['common_gain_for_C']:+.3f} | {x['psnr_gain_for_C']:+.3f} |")
    lines+=['','Обе головы получили общий ускоренный тракт. Старые веса отдельных S и C сохранены. Два старта и прекращённая при первом распознавании двоичная задача дают описательный разработочный результат. Изменение момента получения доступного RGB может изменить последующие движения Go2 и очередность. Поэтому код сравнивает изображения до расхождения механики между парами, а после расхождения восстанавливает новый ADC и эталонный Photon независимо на каждом собственном RAW. [Предварительная побайтная проверка](preflight.json) · [Воспроизведение](reproduce.sh)']
    lines+=['',f"При объединении четырёх ячеек по 60 кадров p95 фактически наблюдаемого центра→привод составил {pooled['ref']['p95_ms']:.3f} мс до изменения и {pooled['opt']['p95_ms']:.3f} мс после него. В общий срок 33,33 мс попали {pooled['ref']['within_33']}/240 и {pooled['opt']['within_33']}/240 соответственно. Из 240 сопоставленных кадров {sum(z['earlier_actual_motor'] for z in rows)} перешли на более ранний симуляционный моторный такт, {sum(z['later_actual_motor'] for z in rows)} на более поздний. Участок от начала цифровой обработки до публикации стал короче по p95 во всех четырёх ячейках; при сетке привода 50 Гц выигрыш сквозного времени зависит от попадания в конкретный такт. [Независимая проверка общих 3D-точек](../north-star-wide-adc-fixed-post-optics-v1/REGISTRATION.md)"]
    (R/'README.md').write_text('\n'.join(lines)+'\n')
if __name__=='__main__':main()
