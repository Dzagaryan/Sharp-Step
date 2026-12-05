import argparse,json
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
H=Path(__file__).resolve().parent
def read(p):return json.loads(p.read_text())
def put(p,v):p.write_text(json.dumps(v,indent=2,allow_nan=False)+'\n')
def avg(vals):return float(np.mean(vals)) if vals else None
def p95(v):
    q=float(np.quantile([np.inf if y is None else y for y in v],.95,method='inverted_cdf'));return q if np.isfinite(q) else None
def match(a,b):
    z=(a==b).reshape(len(a),-1).all(1);idx=np.flatnonzero(~z);return int(idx[0]) if len(idx) else len(a)
def info(path,case):
    data=read(path);frames=data['frames'][:60];ing=read(case/'ingress.json');ideal=[v['at_use_error_px'] for v in frames if v['at_use_error_px'] is not None]
    return dict(correct_timely=data['at_use_timely'],correct=data['at_use'],center_correct=data['primary_correct'],target_visible_at_center=data['primary_visible'],
        measured_at_use=len(ideal),mean_error_px=avg(ideal),mean_angular_aim_deg=avg([v['at_use_aim_deg'] for v in frames if v['at_use_aim_deg'] is not None]),time_common=p95([v['common_ms'] for v in frames]),time_own=p95([v['observed_ms'] for v in frames]),
        used=data['primary_receipts'],used_all=data['receipts'],qualified=data['qualified'],decision_ms=data['decision_p95_ms'],post_ms=data['post_p95'],fps=data['fps'],rtf=data['rtf'],peak_geom=data['geometry'],
        stable=bool(data['geometry']['2.0']['height']>=.20 and data['geometry']['2.0']['tilt']<=50),triggers=data['triggers'],sensor_packets=ing['telemetry_invocations'],copied_command_vectors=ing['command_copies'])
def make(out,stage):
    design=read(H/'design.json');routes=sorted(set(q[0] for q in design[stage]));cmp={};per={};cl=[]
    for s in routes:
        z={};per[s]={}
        for a in design['arms']:
            case=H/'cases'/(s+'-'+a);per[s][a]=info(out/'scores'/(s+'-'+a+'.json'),case)
            with np.load(case/'actors.npz') as act,np.load(case/'physics/trajectory.npz') as body,np.load(case/'vision/frames.npz') as v:
                z[a]=dict(action=act['raw_actor'],command=act['body_request'],position=body['camera_position_m'][0],image=v['enhanced'])
        cmp[s]={}
        for a,b in [('RJ','RS'),('RJ','RSJ'),('RSJ','RS')]:
            cmp[s][a+' vs '+b]={k:match(z[a][k],z[b][k]) for k in z[a]}
        st=read(out/'static'/(s+'.json'))
        assert list(st['primary']['arms'])==['RS','RJ','RSJ'];cl.append(st)
    qa=all(v['qualified'] and v['stable'] for z in per.values() for v in z.values())
    diff={k:[z['RJ']['correct_timely']-z[b]['correct_timely'] for z in per.values()] for k,b in [('RJ vs RS','RS'),('RJ vs RSJ','RSJ')]}
    actual=any(cmp[k]['RJ vs RS']['command']<124 and cmp[k]['RJ vs RS']['position']<497 and v['RJ']['correct_timely']!=v['RS']['correct_timely'] for k,v in per.items())
    gate=design['gate'];conditions=dict(complete_timing_and_stability=qa,net_action_improvement=sum(diff['RJ vs RS'])>=gate['net_advantage_frames'],no_regression_each_state=min(diff['RJ vs RS'])>=gate['min_per_route'],within_two_of_full=sum(diff['RJ vs RSJ'])>=gate['min_vs_full'],physical_and_action_difference=actual)
    decision=dict(stage=stage,passed=all(conditions.values()),conditions=conditions,differences=diff,states=routes)
    put(out/(stage+'-gate.json'),decision)
    sc={}
    for a in design['arms']:
        m={k:avg([q['primary']['arms'][a]['post'][k]['window_mean'] for q in cl if q['primary']['arms'][a]['post'][k]['window_mean'] is not None]) for k in ['epe','retention','all_epe','all_retention']}
        m.update({k:avg([q['photo'][a]['post'][k]['all72'] for q in cl]) for k in ['full','crop8']});sc[a]=m
    coverage={k:sum(q['primary']['counts'][k] for q in cl) for k in ['windows','initial','geometric','sharp','supported']}
    put(out/(stage+'-results.json'),dict(routes=per,common_prefix=cmp,gate=decision,static_coverage=coverage,static_metrics=sc))
def report(out):
    d=read(out/'pilot-results.json');tit=['# Подключение истории команд к регулятору наведения Go2']
    for stage,x in [('DEV',d)]+([('Перспективные старты',read(out/'prospective-results.json'))] if (out/'prospective-results.json').exists() else []):
        rows=x['routes'];n=60*len(rows)
        cnt=lambda arm,k:sum(v[arm][k] for v in rows.values())
        tit+=[f"## {stage}",f"Основная оценка — своевременно принятая координата, верная относительно реальной цели на моторном такте. RJ достиг {cnt('RJ','correct_timely')}/{n}, RS {cnt('RS','correct_timely')}/{n}, полный RSJ {cnt('RSJ','correct_timely')}/{n}. Все участники получают один свежий кадр GS8, ни один не ожидает следующего показания сенсора. Сцена имеет неизменный оранжевый материал и общий свет 1000 электронов на 8 мс.",
          '| Старт, регулятор | Фактические приёмы / 60 | Верная цель на съёмке / 60 | Верная на такте / 60 | Верная в срок / 60 | p95 общей сетки / своего центра, мс | p95 вычисления регулятора, мс | Ошибка X, пиксели, среди измеренных | Импульсы, frame_id |',
          '|---|---:|---:|---:|---:|---:|---:|---:|---|']
        for s,arms in rows.items():
            for a,v in arms.items():
                fmt=lambda z:'∞' if z is None else f'{z:.2f}'
                tit.append(f"| {s} {a} | {v['used']} | {v['center_correct']} | {v['correct']} | {v['correct_timely']} | {fmt(v['time_common'])} / {fmt(v['time_own'])} | {v['decision_ms']:.3f} | {fmt(v['mean_error_px'])} ({v['measured_at_use']}) | "+', '.join(str(q['frame']) for q in v['triggers'])+' |')
        g=x['static_coverage'];tit+=[f"Сначала RS выбрал {g['initial']} неподвижных углов пола и ограждений в своих истинных центрах. На всех трёх путях {g['geometric']} успели сохранить полную видимость 12 кадров и {g['sharp']} сохранили эталонный резкий трек ({g['supported']}/{g['windows']} окон). Общая опора исключает движущуюся цель. Фотометрия включает всю сцену и все 72 собственных кадра каждого пути.",
          '| Контроллер | Угловой EPE, px192 | Удержание | EPE со штрафом за физические потери | Полный / crop8 PSNR, дБ |','|---|---:|---:|---:|---:|']
        for a,v in x['static_metrics'].items():tit.append(f"| {a} | {v['epe']:.3f} | {v['retention']:.3f} | {v['all_epe']:.3f} | {v['full']:.2f} / {v['crop8']:.2f} |")
        if stage=='DEV':
            gate=x['gate'];tit +=[f"Заранее заданный допуск к новым состояниям {'выполнен' if gate['passed'] else 'не выполнен'}. По отдельным стартам число дополнительных своевременных координат RJ против RS: {gate['differences']['RJ vs RS']}, RJ против RSJ: {gate['differences']['RJ vs RSJ']}. Для перехода требовалось ≥4 к RS из 120, без потери в отдельном старте, и минимум −2 к RSJ вместе с изменением реальной команды, пути и целевого действия. [Все условия](pilot-gate.json)"]
    tit+=['Каждая камера управляет своим Go2; после изменённой команды реальные траектории и её будущие RGB могут расходиться. Низкоуровневый актор у всех один и получает штатные 235 входов. К опережающей голове RJ приходят только измеренный текущий RGB и пять ранее выданных векторов, к RS — RGB и уже доступные измерения; RSJ получает оба источника. Чистая командная голова не участвовала в физическом управлении. Два известных старта ранее выбирались по факту наличия потери; результаты не являются внешним подтверждением. [Регистрация](REGISTRATION.md) · [Действия и оптика](pilot-results.json) · [Все маршруты и реальные сенсорные аудиты](scores) · [Общие моторные такты и чувствительность времени](TIMING.md) · [Фиксированные головы и исходная задача прогноза](../north-star-wide-modality-forecast-dev-v1/README.md)']
    (out/'README.md').write_text('\n\n'.join(tit).replace('|\n\n|','|\n|')+'\n')
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('stage');p.add_argument('--out',type=Path,default=H);a=p.parse_args();make(a.out,a.stage);report(a.out)
