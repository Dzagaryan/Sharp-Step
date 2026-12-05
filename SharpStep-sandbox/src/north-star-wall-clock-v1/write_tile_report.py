"""Render the final comparison from full serial/parallel results after QA."""
from pathlib import Path
import json
from score_photon_wall import ROOT, ARMS

fmt=lambda x,n=2: f'{x:.{n}f}'.replace('.',',')

if __name__=='__main__':
    src=json.loads((ROOT/'photon-tile-results.json').read_text());validation=json.loads((ROOT/'tile-noise-validation.json').read_text())
    assert all(x['all_done_and_passed'] for x in src['optical_and_noise_qa'].values())
    rows=[]
    for mode in ('serial','parallel'):
        for arm in ARMS:
            data=src['series'][mode]['arms'][arm];q=data['mean_route_quality']['output'];s=data['stage_median_of_route_p95_ms'];assert data['routes']==12
            rows.append(f"| {mode} | `{arm}` | {data['applied']}/{data['frames']} | {data['within_nominal_budget']} | {data['qualifying_routes']}/12 | {fmt(data['p95_scheduled_center_to_apply_ms'])} | {fmt(s['noise_emulation'])} | {fmt(q['mean_frame_psnr_db'],3)} | {fmt(q['endpoint_px_at_192'],4)} |")
    c=src['series']['parallel']['arms'][ARMS[0]];speed=src['serial_minus_parallel_by_comparator'][ARMS[0]];paired=src['series']['parallel']['paired_C_vs'];tot=sum(q['noisy_bytes_matched'] for q in src['optical_and_noise_qa'].values())
    def effect(d,unit):return f"{fmt(d['mean'])} {unit} [{fmt(d['bootstrap_95'][0])}, {fmt(d['bootstrap_95'][1])}]"
    def arm_effect(comp,metric,unit):
        d=paired[comp][metric];return f"{fmt(d['mean'])} {unit} [{fmt(d['paired_bootstrap_95'][0])}, {fmt(d['paired_bootstrap_95'][1])}]"
    text=f'''# Настольный Photon с параллельной численной камерой

Одно и то же фотонное изображение теперь можно сформировать из шести горизонтальных полос. Шум считывания генерируется после решения об экспозиции. Интенсивность каждого пикселя становится доступна только после интегрирования его физической экспозиции, затем выполняется пуассоновская выборка и обычная цифровая обработка. Последовательная и параллельная реализации используют идентичные независимые генераторы для одного и того же пикселя и кадра. Изменена вычислительная реализация синтетической камеры. Одним способом сравниваются C, S и fixed8 на тех же 12 маршрутах, по 36 кадров в каждом. Каждое изображение направлялось на детекцию и фактическое применение штатных целей двенадцати приводов Go2.

| Эмуляция | Метод | Применено | Действие ≤33,33 мс | Допущено по p95 | Объединённый p95 до действия, мс | Медиана маршрутных p95 вычисления шума, мс | PSNR, dB | Ошибка LK при ширине 192, px |
|---|---|---:|---:|---:|---:|---:|---:|---:|
'''+ '\n'.join(rows)+f'''

У параллельного C фактическая частота выдачи улучшенного RGB между первым и последним кадром лежала в диапазоне {fmt(c['enhanced_rgb_rate_hz_range'][0])}–{fmt(c['enhanced_rgb_rate_hz_range'][1])} FPS. Из {c['frames']} назначенных экспозиций затвор 2 мс выбран {c['two_ms_frames']} раз. Выбор выдержки зарегистрирован до фактического открытия на {c['programmed_before_open']}/{c['frames']}, карты готовы на {c['maps_before_open']}/{c['frames']}. Процент кадров, прошедших одно-кадровый срок, и доля пройденных маршрутов оцениваются отдельно от средней частоты кадров.

При сравнимом попарном вычислении C выигрыш параллельной эмуляции против последовательной по внутримаршрутному p95 самого генератора составляет {effect(speed['emulated_sensor_p95_ms'],'мс')}, по p95 возраста применённого изображения — {effect(speed['center_to_applied_p95_ms'],'мс')}. Это измеренная экономия вычисления синтетического сигнала камеры и её прохождения через дискретный контроллер. Остальные варианты получили тот же механизм. Один и тот же псевдослучайный поток в изменившейся траектории может дать разные кадры, потому что иная команда меняет следующую позу камеры. Поэтому отдельный аудит повторяет каждый индивидуальный оптический вход другой реализацией.

У **C относительно S** средняя парная разница маршрутных p95 на параллельной камере равна {arm_effect(ARMS[1],'latency_advantage_ms','мс')}, у **C относительно fixed8** — {arm_effect(ARMS[2],'latency_advantage_ms','мс')}. Положительное число означает более раннее применение C. Интервалы описательные, получены бутстрепом по 12 независимым маршрутам. Изменение PSNR C относительно fixed8 — {arm_effect(ARMS[2],'quality_gain_db','dB')}. Шестиполосная реализация задала другой псевдослучайный поток, чем исходный единый генератор в `PHOTON_WALL.md`. Изменение между теми двумя таблицами само по себе не измеряет эффект параллелизма. Для него берутся только две строки с одними и теми же полосами, нагрузкой и предзагрузкой read noise.

## Независимые проверки

- Обе реализации дали равные байты в {validation['exact_image_pairs']} контрольных парах. Шесть проверок среднего и дисперсии охватывают три интенсивности и две выдержки. Максимальное относительное отклонение дисперсии от физической модели с последующим RGB8-квантованием составило {fmt(100*max(abs(q['relative_error']) for q in validation['monte_carlo']),2)}%.
- На всех {tot} фактически использованных входах противоположная реализация воспроизвела байты шумного RGB на соответствующей реальной траектории. Каждый кадр прошёл сравнение 24/96 подкадров, RGB хеши сохранены. Выходы после фильтра совпадают с детекторным входом, а запланированное yaw проверено по нативному событию применения.
- Сценарии и стохастическая схема записаны в `tile-registration.json`, SHA в `tile-freeze.sha256`, метрики и все знаменатели в `photon-tile-results.json`. Для проверки используйте `check_tile_noise.py`, `audit_tile_cases.py` и `tile_reports.py`. Полный журнал находится в `photon-tiles-serial` и `photon-tiles-parallel`. Для особого срока по классу действия применяется отдельный `control_gs/score_wall_action.py`.
'''
    (ROOT/'PHOTON_TILES.md').write_text(text)
