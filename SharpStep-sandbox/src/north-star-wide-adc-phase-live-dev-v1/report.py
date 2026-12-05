"""Summarize actual motor receipts against common and exposure timestamps and independently scored optics."""
import json
from pathlib import Path
import numpy as np
R=Path(__file__).resolve().parent;OPT=R.parent/'north-star-wide-adc-phase-optics-dev-v1'
def read(p):return json.loads(p.read_text())
D=read(R/'design.json')
def q(x):return float(np.quantile(x,.95,method='higher'))
def score(r,c,a):return read(R/'cases-scores'/f'{r}-{c}-{a}.json')
def arm_metrics(rows):
    primary=[f for row in rows for f in row['frames'][:60]]
    def times(k):return [f[k] if f[k] is not None else np.inf for f in primary]
    # Frames not actually consumed always count as untimely; their p95 age is infinite.
    own,common,scheduled=map(times,('observed_ms','observed_common_ms','common_ms'))
    return dict(n=len(rows),receipts=sum(r['receipts'] for r in rows),primary=len(primary),common_p95=q(common),own_p95=q(own),scheduled_p95=q(scheduled),
                common_on_time=sum(x<=1000/30 for x in common),own_on_time=sum(x<=1000/30 for x in own),common_full=float(np.mean([f['full'] for f in primary])),
                own_full=float(np.mean([f['own_full'] for f in primary])),common_crop=float(np.mean([f['crop'] for f in primary])),
                own_crop=float(np.mean([f['own_crop'] for f in primary])),qualified=sum(r['qualified'] for r in rows),
                sign_correct=sum(r['event_correct'] for r in rows),early_marker_correct=sum(r['correct_before'] for r in rows),early_marker_total=sum(r['n_before'] for r in rows),
                event_native_ticks=[round(50*r['event_motor_native_s']) if r['event_motor_native_s'] is not None else None for r in rows],
                event_delays_ms=[r['event_to_motor_ms'] for r in rows],max_debt95=max(r['p95_debt'] for r in rows),min_fps=min(r['fps'] for r in rows))
def eval_scores(g,a,clock,key):
    return g['primary']['arms'][a][clock]['post'][key]['window_mean']
def json_safe(value):
    if isinstance(value,dict):return {k:json_safe(v) for k,v in value.items()}
    if isinstance(value,(tuple,list)):return [json_safe(v) for v in value]
    if isinstance(value,np.generic):value=value.item()
    if isinstance(value,float) and not np.isfinite(value):return '+infinity' if value>0 else '-infinity' if value<0 else 'undefined'
    return value
def main():
    rows={(r,kind,a):score(r,kind,a) for r,kind,a in D['assignments']}
    grid=read(OPT/'grid.json')
    s={a:arm_metrics([x for k,x in rows.items() if k[2]==a]) for a in D['arms']}
    contrasts=[];direct=[];event=[]
    for spec in D['clips']:
        route=spec['clip_id'];frame=spec['cue_frame']
        for kind in ('red','green'):
            group=next(v for v in grid.values() if v['all']['route']==route and v['all']['kind']==kind)
            for head in ('S','C','L'):
                a,b=head+'0',head+'7';x,y=rows[(route,kind,a)],rows[(route,kind,b)]
                optic=group[head]
                contrasts.append(dict(route=route,kind=kind,head=head,
                    common_gain_ms=x['common_observed_p95']-y['common_observed_p95'],own_gain_ms=x['observed_p95']-y['observed_p95'],
                    common_epe_gain=eval_scores(optic,a,'common','epe')-eval_scores(optic,b,'common','epe'),
                    own_epe_gain=eval_scores(optic,a,'own','epe')-eval_scores(optic,b,'own','epe'),
                    retention_difference_pp=100*(eval_scores(optic,b,'common','retention')-eval_scores(optic,a,'common','retention')),
                    common_psnr_gain=y['primary_psnr']-x['primary_psnr'],common_crop_gain=y['primary_crop']-x['primary_crop'],
                    common_sharp=optic['primary']['common_sharp'],fresh_action_ms=1000*(y['event_motor_native_s']-x['event_motor_native_s']) if x['event_correct'] and y['event_correct'] else None))
            for a in D['arms']:
                x=rows[(route,kind,a)];p=R/'cases'/f'{route}-{kind}-{a}';w=read(p/'material-witness.json')
                main=x['frames'][frame]
                event.append(dict(route=route,kind=kind,arm=a,signal_s=w['native_s'],target_frame=frame,
                              post_samples_at_target=main['new_material_samples'],class_source=x['signal_source_frame'],source_samples=x['signal_source_new_samples'],tick=round(50*x['event_motor_native_s']) if x['event_motor_native_s'] is not None else None,
                              source_sign=x['signal_output'],correct=x['event_correct'],event_wall_ms=x['event_to_motor_ms']))
            all_opt=group['all'];base_names=('S0','S7','L0','L7')
            for a in ('C0','C7'):
                x=rows[(route,kind,a)];e=eval_scores(all_opt,a,'common','epe');ret=eval_scores(all_opt,a,'common','retention')
                rivals=[]
                for base in base_names:
                    y=rows[(route,kind,base)]
                    g=y['common_observed_p95']-x['common_observed_p95']
                    gain=eval_scores(all_opt,base,'common','epe')-e
                    rr=100*(ret-eval_scores(all_opt,base,'common','retention'))
                    ps=x['primary_psnr']-y['primary_psnr'];cr=x['primary_crop']-y['primary_crop']
                    rivals.append(dict(rival=base,time_gain=g,epe_gain=gain,retention_gain_pp=rr,full_gain=ps,crop_gain=cr,
                                       all_criteria=bool(g>=5 and gain>=.020 and rr>=-3 and ps>=-.1 and cr>=-.1)))
                fastest=min(base_names,key=lambda n:rows[(route,kind,n)]['common_observed_p95'])
                direct.append(dict(route=route,kind=kind,arm=a,fastest_sensor=fastest,
                                   rivals=rivals,versus_fastest=next(v for v in rivals if v['rival']==fastest)['all_criteria']))
    overall=dict(arms=s,phase_contrasts=contrasts,direct=direct,event=event)
    (R/'results.json').write_text(json.dumps(json_safe(overall),indent=2,allow_nan=False,default=lambda z:z.item())+'\n')
    lines=['# Ранний затвор и свежесть внешнего сигнала в контуре Go2','',
     'На двух открытых движениях сравниваются при −7,5 и 0 мс ранний сенсорный регулятор S, тот же тип регулятора C с историей ранее выданных команд и сенсорный L с адаптивным затвором 8/20 мс. При красном и зелёном внешних материалах направление первого ответного моторного действия должно быть противоположным. Реальная физика 200 Гц, камера 384×216 при 30 Гц, привод 50 Гц. [Регистрация](REGISTRATION.md)','',
    '| Контур | Квитанции из 288 | p95 общий / собственный, мс | Успели от общего / собственного, из 240 | PSNR full общий / собственный, дБ | crop8 общий / собственный, дБ | Правильный ответ из 4 |','|---|---:|---:|---:|---:|---:|---:|']
    for a,x in s.items():
        lines.append(f"| {a} | {x['receipts']} | {x['common_p95']:.2f} / {x['own_p95']:.2f} | {x['common_on_time']} / {x['own_on_time']} | {x['common_full']:.2f} / {x['own_full']:.2f} | {x['common_crop']:.2f} / {x['own_crop']:.2f} | {x['sign_correct']} |")
    lines+=['','Первые 60 кадров каждого проезда образуют основную оценку. Возраст отсчитывается до физической записи действия от соответствующего интерполированного физического центра в монотонных часах. Общий центр c определяет свежесть, нужную контроллеру. Общий резкий кадр и координаты 3D строятся заново в c. Номер кадра и общий момент применения сохранены для обеих фаз. Для установленного смещения он отличается от своего оптического центра ровно на 7,5 мс. Даже при полностью сохранённой очереди можно вовремя доставить изображение прошлого движения. Срок 33,33 мс характеризует обработку. Для этой задачи собственный физический последний безопасный такт коррекции не калибровался на интервенционных прогонах.','',
        '| Старт / материал | Голова | Выигрыш p95 общий / свой, мс | Выигрыш EPE общий / свой, px192 | Изменение полного PSNR общего, дБ | Изменение срока верного привода, мс | 3D-опоры |','|---|---|---:|---:|---:|---:|---:|']
    for x in contrasts:
        fd=x['fresh_action_ms'];v='—' if fd is None else f'{fd:+.0f}'
        lines.append(f"| {x['route']} {x['kind']} | {x['head']} | {x['common_gain_ms']:+.2f} / {x['own_gain_ms']:+.2f} | {x['common_epe_gain']:+.3f} / {x['own_epe_gain']:+.3f} | {x['common_psnr_gain']:+.2f} | {v} | {x['common_sharp']} |")
    lines+=['','Положительный выигрыш p95 или EPE означает уменьшение. Положительное изменение срока верного привода означает более позднее физическое действие. Визуальное распознавание получает только доставленный полноразмерный RGB и выдаёт фиксированное направление на два настоящих моторных такта. Оно не получает истинное время, цвет, координаты, позу или яркость. Одна и та же голова проверена с обоими материалами. [Независимая сверка нового события](../north-star-wide-material-freshness-dev-v1/REGISTRATION.md)','',
        '| Старт / цвет | Фаза и голова | Новые отсчёты в кадре события из 24 | Кадр распознавания | Такт ответа | От события до действительного привода, мс |','|---|---|---:|---:|---:|---:|']
    for x in event:
        v=x['event_wall_ms'];stamp='—' if v is None else f'{v:.2f}'
        lines.append(f"| {x['route']} {x['kind']} | {x['arm']} | {x['post_samples_at_target']} | {x['class_source']} | {x['tick']} | {stamp} |")
    count=sum(x['versus_fastest'] for x in direct);phasefive=sum(np.isfinite(x['common_gain_ms']) and x['common_gain_ms']>=5 for x in contrasts)
    lines+=['',f"Из 12 назначенных фазовых сравнений в {phasefive} сравнениях с конечными обеими оценками общий p95 снизился минимум на 5 мс. Каждый вытесненный кадр прибавляет +∞ к своему знаменателю. В оптическом отчёте видимое видео и моторную доставку нужно читать отдельно. При одновременной проверке скорости, общей геометрии EPE на одних и тех же точках, полного/crop PSNR и удержания C0/C7 прошли все проектные численные пороги относительно быстрейшего из четырёх технически исправных сенсорных соперников в {count}/8 сравнений. Эта оценка описывает данный DEV-набор. Недостатки двух открытых стартов и отсутствие независимой проверки безопасного действия ограничивают перенос на новые ситуации. [Полный расчёт](results.json)",'',
        'Все выдержки, включая первый GS20 с отрицательным началом у L7, реконструируются с реальным предтактовым положением камеры. Два независимых скалярных пересчёта восстанавливают 24 подкадра с измеренной позой подвижного тела, фотонами и временем изменения USD-материала, коды ADC14, тональную шкалу, результат Photon и полный реально полученный мотором RGB. Код поставки и прежний оттенок находятся в физическом слое. Отдельно проверены все вызовы замороженной модели, знаки, фактические суставные цели и момент записи. [Повтор](reproduce.sh) · [Оптическая проверка](../north-star-wide-adc-phase-optics-dev-v1/README.md)']
    (R/'README.md').write_text('\n'.join(lines)+'\n')
if __name__=='__main__':main()
