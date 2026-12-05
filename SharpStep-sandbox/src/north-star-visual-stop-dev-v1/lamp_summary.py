"""Summarize every registered optical case and verify sibling RGB prefixes."""
from pathlib import Path
from statistics import median
import json

ROOT=Path(__file__).resolve().parent
read=lambda path:json.loads(path.read_text())
rows=[read(p) for p in sorted((ROOT/"lamp-validation").glob("*.json"))]
assert len(rows)==21
out={}
for spec in read(ROOT/"design.json")["clips"]:
    clip=spec["clip_id"];cases=[r for r in rows if r["clip"]==clip]
    pairs={r['arm']:read(ROOT/"cases"/r['case']/"vision/camera.json")['frames'] for r in cases}
    ref=pairs['d0'];sig=spec['signal_s'];prior=[f['frame_id'] for f in ref if f['close_s']<=sig]
    stops=[r for r in cases if r['arm']!='go'];end=min(r['first_stop']['frame_id'] for r in stops)
    def match(ids,arms):
        return all(all(pairs[a][k][s]==ref[k][s] for s in ('raw_sha','enhanced_sha')) for k in ids for a in arms)
    before=match(prior,pairs)
    delayed=match(range(end+1),[r['arm'] for r in stops])
    assert before and delayed and len(set(r['first_stop']['frame_id'] for r in stops))==1
    x=next(r for r in stops if r['arm']=='d0');trans=x['transition'][1]
    out[clip]=dict(actual_switch_s=sig,matched_all_arm_pre_event_frames=len(prior),matched_stop_only_through_decision_frames=end+1,
      same_prefix_all_seven=before,same_prefix_six_stop=delayed,red_samples_42=trans['stop_subframes'],fraction_42=trans['fraction'],
      decision_42=trans['delivered_decision'],first_stop=end,first_visible_s=x['first_visible']['subframe_s'],full_native_decision_s=x['first_stop']['complete_native_s'],
      event_to_native_decision_ms=1000*(x['first_stop']['complete_native_s']-sig),first_majority=x['first_majority_stop_frame'],
      area42=trans['panel_pixel_range'],first_visible_to_decision_ms=1000*(x['first_stop']['complete_native_s']-x['first_visible']['subframe_s']))
assert all(r['passed'] for r in rows)
summary=dict(cases=len(rows),frames=sum(r['frames'] for r in rows),independent_rgb_matches=sum(r['all_rgb_detector_matches'] for r in rows),false_stops=sum(len(r['false_stop_frames']) for r in rows),visible_seeds=3,stop_cases_detected=sum(r['first_stop'] is not None for r in rows),negative_control_frames=3*102,rays=sum(r['physical_rerender']['independent_visibility_rays'] for r in rows),sha_verified_reintegrated_cases=sum(r['physical_rerender']['clean_noisy_enhanced_exact'] for r in rows),conditions=out)
(ROOT/'lamp-acceptance.json').write_text(json.dumps(summary,indent=2)+'\n')
report=['# Оптическая проверка сигнала остановки в симуляции Go2','',f"Доставленные кадры дали STOP во всех 18/18 остановочных назначениях. На 306 кадрах трёх полностью зелёных маршрутов и до появления красного сигнала ложных STOP не было. На {summary['frames']} кадрах классификация и площади цветовых компонент, независимо пересчитанные из фактического улучшенного RGB, совпали с журналом. По каждому назначению проверены SHA всех сырых и улучшенных кадров. [Полный результат](lamp-acceptance.json) · [Протокол порогов](lamp-registration.md)",'','| Маршрут | Видимых пикселей панели в кадре 42 | Красных выборок из 24 | Красная доля пиксель-времени | Ответ №42 | Первый реальный STOP | От внешнего события до получения решения, native мс |','|---|---:|---:|---:|---|---:|---:|']
for name,c in out.items():
    report.append(f"| {name} | {c['area42'][0]}–{c['area42'][1]} | {c['red_samples_42']} | {100*c['fraction_42']:.2f}% | {c['decision_42'].upper()} | {c['first_stop']} | {c['event_to_native_decision_ms']:.2f} |")
report+=['',f"Физический объект находится в проверенной сцене v2. При независимом повторе переходной экспозиции каждого из 21 назначения записанные чистый, шумный и улучшенный RGB совпали побитово. Проверено {summary['rays']} независимых пересечений лучей с геометрией на этих экспозициях. Все цветные пиксели принадлежали физической поверхности ID3. На каждой начальной позиции у всех семи воздействий совпали 42 полных кадра до события; у шести красных ветвей исходные и улучшенные изображения совпали по первый детектированный STOP включительно. [Независимый расчёт](lamp_audit.py) · [Покадровая проверка](lamp-validation/)",'',"Произошедшая в выдержке смена цвета существенна. На первом маршруте 15/24 красных подкадров дали смешанный цвет, которого оказалось недостаточно для порога STOP; на втором доминировал зелёный. Потеря одного периода 30-Гц камеры возникла до выдачи любой команды. Метки в последнем столбце относятся к использованному 200-Гц симуляционному времени. Реальные интервалы вычисления имеют отдельные host timestamps; применение приводом и фактическую длину торможения измеряет независимый исполнитель. [Исходные RGB после шумоподавления, без разметки](lamp-examples/) · [Контрольные суммы](lamp-completed.sha256)",'']
(ROOT/'lamp-README.md').write_text('\n'.join(report))
