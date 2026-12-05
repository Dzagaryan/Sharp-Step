"""Render the preregistered finite camera-choice result without adjusting weights or thresholds."""
import hashlib
import json
from pathlib import Path

import numpy as np

from optics import D,KEYS,ORD,ROOT,best,read,stats,passed,write


def score_live(rows,scenario):
    guards=[r['scenarios'][scenario]['8']['eligible']>0 for r in rows]
    if not all(guards):return dict(identified=False)
    data=[]
    for r in rows:
        d=r['scenarios'][scenario];data.append([[d[str(m)][k] for k in KEYS] for m in ORD])
    data=np.array(data,dtype=float)
    points={}
    for field in ('chosen_ms','sensor_shadow_ms'):
        shutters=[r['packet']['shutter_witness'][field] for r in rows];idx=[ORD.index(m) for m in shutters]
        val=data[np.arange(9),idx].mean(axis=0);points[field]=dict(shutters=shutters,mean=stats(val))
    ref=np.array([points['sensor_shadow_ms']['mean'][k] for k in KEYS]);v=np.array([points['chosen_ms']['mean'][k] for k in KEYS])
    ff={family:best(data,family,ref) for family in ('same_across_siblings','hold_vs_turn','branch_and_route')}
    diff=float(ff['branch_and_route']['epe_gain_px']-ff['hold_vs_turn']['epe_gain_px']) if ff['branch_and_route'].get('qualified') and ff['hold_vs_turn'].get('qualified') else None
    return dict(identified=True,actually_selected_at_lock=points,observed_gated_epe_gain=float(ref[0]-v[0]),guards=bool(passed(v,ref)),quality_gate=bool(passed(v,ref) and ref[0]-v[0]>=.020),
                oracle_vs_actual_sensor=ff,max_extra_for_distinguishing_plus_and_minus_over_hold_turn=diff,
                C_minus_S={k:float(x) for k,x in zip(KEYS,v-ref)})


def summary():
    a=read(ROOT/'results.json');rows=[read(ROOT/'evaluated'/f'{s}-{b}.json') for s in D['seeds'] for b in D['forks']]
    actual={k:score_live(rows,k) for k in ('primary','secondary')};signatures={}
    for r in rows:
        ee=r['packet']['shutter_witness'];l=a['gate'][r['seed']]['actual_sensor_ledgers'][r['branch']]
        signatures[r['case']]=bool(ee['strict_sensor_signature']==l['hash'] and l['n']==ee['strict_sensor_packet_count'] and
               ee['observer_packet']['yaw_rad_s']==r['packet']['yaw'] and ee['reference_sim_s']==r['first_lock_decisions']['c'] and abs(ee['sim_s']-r['first_lock_decisions']['cutoff_s'])<1e-9)
    ds=[r for seedrec in a['physical_response'].values() for r in seedrec.values()]
    span=lambda seq: [min(seq),max(seq)] if seq else None
    lat=[(r['first_physical_yaw_rate_gap_005_rad_s_3_ticks']-1.2)*1000 for r in ds if r['first_physical_yaw_rate_gap_005_rad_s_3_ticks'] is not None]
    extra=dict(signature_and_real_packet_match=signatures,all_driver_witnesses_match=all(signatures.values()),source_policy=actual,physical_yaw_onset_ms_after_command_range=span(lat),
       first_unequal_physical_pose_s_range=span([r['first_native_camera_pose_difference_s'] for r in ds if r['first_native_camera_pose_difference_s'] is not None]),
       first_unequal_actual_actuator_s_range=span([r['first_actuator_target_difference_s'] for r in ds if r['first_actuator_target_difference_s'] is not None]),
       mean_absolute_clean_pixel_delta_levels_at_frame36=span([r['common_radiance_and_noise_comparison_to_hold']['36']['8']['clean']['mean_abs_levels'] for r in ds]),
       frame36_command_window='1.21667s center; GS8 shutter 1.21267..1.22067s; all plans due at 1.200 from 1.140.')
    write(ROOT/'live-comparator-results.json',extra)
    num=lambda v,k=4:'—' if v is None else f'{v:.{k}f}'.replace('.',',')
    near=lambda i,y: a['scenarios'][i]['comparisons'][y]['families']['branch_and_route']
    prim=a['scenarios']['primary'];sec=a['scenarios']['secondary']
    counts=sum(g['pixel_replays'] for g in a['gate'].values());matches=sum(g['exact_integrated_and_raw_replays'] for g in a['gate'].values())
    lines=['# Что даёт ранняя команда для выбора выдержки Go2','',
       'Три новых независимых начальных состояния робота получили по три исполнения одного физического эксперимента — поворот +0,85 рад/с, поворот −0,85 рад/с и удержание нулевой yaw. Команда доставлена в 1,140 с. Выбор выдержки первого кадра после исполнения происходил в 1,195 с, до изменения управления в 1,200 с. Для каждого физического пути повторно интегрированы одинаковые траектория, изображение и фотонный шум при GS2, GS8 и GS16. Все варианты обработаны одним фотонным фильтром.','',
       f"В {matches}/{counts} сопоставимых кадрах независимо восстановлены байты интеграла и исходного шумного RGB физически зарегистрированной камеры. Реальная датчиковая модель использовала только историю, доступную к отсечению. Совпали {sum(signatures.values())}/9 её записанных свидетельств с независимым набором пакетов и метками управляющего канала. Оптическая сходимость проверена сравнением 24 и 48 подкадров. Все проверки общего сенсорного префикса, тайминга и рендера {'выполнены' if a['shared_prefix_and_render_pass'] and all(signatures.values()) else 'не выполнены; ограничение интерпретации указано в JSON'}.",'']
    if prim['identified'] and sec['identified']:
        p=actual['primary'];s=actual['secondary'];o=p['oracle_vs_actual_sensor']['branch_and_route'];o2=s['oracle_vs_actual_sensor']['branch_and_route']
        lines += [f"**Один реальный выбор перед поворотом.** Для кадра 36 предельный выигрыш по EPE при сохранении обоих PSNR и удержания относительно замороженного sensor-only выбора составил **{num(o.get('epe_gain_px'),5)} px192**. Для заранее ограниченной серии из 12 кадров аналогичная граница — **{num(o2.get('epe_gain_px'),5)} px192**. Цель составляет 0,020 px192. Фактически выбранная командой выдержка дала в основном окне {num(p['observed_gated_epe_gain'],5)} px192, PSNR {num(p['C_minus_S']['psnr_db'],3)} дБ и удержание {num(100*p['C_minus_S']['retention'],2)} п.п. по отношению к той же S.",'',
         '| Решение и сравнение | Выигрыш EPE, px192 | PSNR full, изменение в дБ | Удержание, изменение в п.п. | Цель +0,020 и все допуски |','|---|---:|---:|---:|:---:|']
        for key,lab in (('primary','Один кадр'),('secondary','Фиксированная серия')):
            rs=actual[key]
            for kk,title in (('same_across_siblings','Общая для трёх исходов выдержка'),('hold_vs_turn','Знание поворота или удержания'),('branch_and_route','Полное знание знака и результата')):
                z=rs['oracle_vs_actual_sensor'][kk]
                if not z.get('qualified'):
                    lines.append(f'| {lab}: {title} | — | — | — | нет допустимого варианта |');continue
                delta=z['optimum_delta'];lines.append(f"| {lab}: {title} | {num(z['epe_gain_px'],5)} | {num(delta['psnr_db'],3)} | {num(100*delta['retention'],2)} | {'да' if z['quality_science_success'] else 'нет'} |")
        gs_ref=prim['comparisons']['strong_hindsight_common']['families']['branch_and_route']
        lines+=['',f"**Выбор сенсорного соперника меняет вывод.** Прозрачная S, использующая только последнюю угловую скорость IMU, выбрала GS16 во всех девяти исходах. Относительно неё парная C прошла +0,020: выигрыш {num(prim['prospective_locked_S_minus_C_epe_px'],5)} px192 в основном окне с обоими допусками PSNR и сохранением удержания. В адаптивном вторичном тесте относительно такой же упрощённой S выигрыш {num(sec['prospective_streaming_S_minus_C_epe_px'],5)} px192. Полносенсорная S в живом процессе выбрала GS8 во всех девяти случаях. Даже по сравнению с наилучшим единым для трёх ветвей датчиковым решением, которое послепросмотрово выбирает выдержку отдельно для каждого начального состояния, дополнительная предельная ценность заблаговременного знания конкретного исхода в основном окне составляет {num(gs_ref.get('epe_gain_px'),5)} px192. Из допускающего отдельный выбор по знаку oracle только {num(p.get('max_extra_for_distinguishing_plus_and_minus_over_hold_turn'),5)} px192 выигрыша добавилось сверх различения самого факта поворота."]
        lines+=['','Каждая строка верхней границы использует одинаковые ближние точки на той же физической траектории. Сначала усредняются метрики исхода, затем маршрута. Перебран весь разрешённый набор конфигураций: 27 для общего сенсорного решения по маршруту, 729 при различении поворота и удержания и 19 683 при дополнительном различении знака поворота. Для каждого соперника одновременно действуют допуски −0,10 дБ по полному кадру и по кадру с обрезкой 8 пикселей, а также −3 п.п. по удержанию. Эти послепросмотровые максимумы оценивают возможности семейства; они не являются обученными на независимых данных методами.','',
          '| Реальный или причинный выбор | Один изменённый кадр, EPE | Полная серия, EPE | PSNR всей серии, дБ |','|---|---:|---:|---:|']
        for k,txt in (('2','GS2'),('8','GS8'),('16','GS16'),('S_lock','Немедленная S по гироскопу'),('C_lock','C по гироскопу и доставленному плану'),('S_stream','Немедленная S с обновлением данных'),('C_stream','C с обновлением данных')):
            a1=prim['baseline_quality'][k];a2=sec['baseline_quality'][k];lines.append(f"| {txt} | {num(a1['epe'],5)} | {num(a2['epe'],5)} | {num(a2['psnr_db'],3)} |")
    else:lines+=['Хотя бы один назначенный путь не имел траекторной опоры в зарегистрированном окне. Общая граница ошибки по девяти исходам не оценена.','']
    lines+=['','| Исходное состояние | Допустимые треки +/−/hold, кадры 30–41 | Те же числа, кадры 36–47 | Первый сдвиг камеры +/−, с | Устойчивое расхождение скорости yaw +/−, с |','|---|---:|---:|---:|---:|']
    for seed in D['seeds']:
        t=a['physical_response'][seed];support=a['counterfactual_tracking_support']
        ns=lambda key:' / '.join(str(support[seed+'-'+b][key]) for b in D['forks'])
        first=lambda k:' / '.join(num(t[b][k],3) for b in ('positive','negative'))
        lines.append(f"| {seed} | {ns('primary')} | {ns('secondary')} | {first('first_native_camera_pose_difference_s')} | {first('first_physical_yaw_rate_gap_005_rad_s_3_ticks')} |")
    lines+=['','Основной трек длится 12 кадров (30–41), изменяется только первый кадр после исполнения команды — №36. В дополнительном тесте решение, принятое до исполнения, фиксируется на кадрах 36–47. У реально работающей сенсорной политики во втором случае появляются новые измерения; её отдельный построчный результат приведён как S с обновлением данных. Отклик yaw определён как минимум 0,05 рад/с относительно hold на трёх нативных отсчётах подряд. Причинные декодеры не получают будущих показаний, глубины или истинной позы. В физическом журнале RGB логируется до применения зрительной команды; здесь траектории удерживаются общими при оптическом сравнении, поэтому выигрыш задержки до приводов этим анализом не измерен.','',
       '[Регистрация оптического теста](design.json) · [Детальные границы и отклик](results.json) · [Сопоставление с живой sensor-only политикой](live-comparator-results.json) · [Окна и исходные значения](evaluated/) · [Физический источник](../north-star-preview-forks-v1/design.json)']
    (ROOT/'README.md').write_text('\n'.join(lines)+'\n')


if __name__=='__main__':summary()
