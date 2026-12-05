"""Summarize matched output quality, timing and input/implementation checks."""
import glob
import hashlib
import json
import math
from pathlib import Path
from statistics import median
P=Path(__file__).resolve().parent
def read(path):return json.loads(path.read_text())
def write(path,value):path.write_text(json.dumps(value,indent=2,ensure_ascii=False)+'\n')
def q95(values):return sorted(values)[math.ceil(len(values)*.95)-1]
def fmt(value,nd=2):return f"{value:.{nd}f}".replace('.',',')
result=read(P/'results.json')
legacy=read(P/'brightness-legacy.json')
oracle=read(P/'gyro-coordinate-audit.json')
parity=read(P/'parity/results.json')
rows=[read(p) for p in sorted((P/'scores').glob('*.json'))]
one=[v for r in rows for v in r['frames']]
assert len(one)==108 and len(rows)==9 and len(result['methods'])==8
assert all([f['frame_id'] for f in r['frames']]==list(range(36,48)) for r in rows)
assert all(f['last_gyro_available_s']<=f['causal_cutoff_sim_s'] for f in one)
base=result['methods']['S'];methods=result['methods']
timing=result['latency_cpu_ms']
sd=[]
for row in rows:
    original=read(P.parent/'north-star-preview-forks-v1'/'cases'/row['case']/'vision/photon-stages.json')
    for f in original['frames']:
        if f['frame_id'] in range(36,48):sd.append(1000*(f['wall_enhanced_ready']-f['wall_noisy_ready']))
assert len(sd)==108 and min(sd)>0
mapcounts=dict(active_nonzero_causal=sum(v['causal_map']['nonzero_pixels']>0 for v in one),active_nonzero_ideal_image_field=sum(v['gtgyro_map']['nonzero_pixels']>0 for v in one))
units='EPE выражена в пикселях для ширины 192, удержание показывает долю исходных ближних точек, сохранившихся до конца 12 кадров.'
ordered=[('Входной шумный RGB',methods['raw']),('Записанный photon_s',base),('DeepBlind',methods['blind_radiometric']),('DeepGyro, доступный IMU',methods['gyro_radiometric']),('DeepGyro, идеальный гироскоп',oracle['active_ideal_gyro_methods']['radiometric'])]
def table_row(label,q):
    return f"| {label} | {fmt(q['epe'],5)} | {fmt(q['retention']*100,2)} | {fmt(q['full_psnr'],3)} | {fmt(q['psnr'],3)} | {fmt(q['mean_signed_levels'],3)} |"
def met_table(pairs):
    return '\n'.join(['| Выход | EPE ↓ | Удержание, % ↑ | PSNR весь кадр, дБ ↑ | PSNR crop8, дБ ↑ | Сдвиг яркости, уровни |','|---|---:|---:|---:|---:|---:|']+[table_row(*p) for p in pairs])
real=methods['gyro_radiometric']
gains={'epe_gain':base['epe']-real['epe'],'retention_delta':real['retention']-base['retention'],'full_delta':real['full_psnr']-base['full_psnr'],'crop_delta':real['psnr']-base['psnr']}
goals=dict(epe_gain=.020,retention_delta=-.03,full_delta=-.10,crop_delta=-.10)
gate={k:gains[k]>=threshold for k,threshold in goals.items()}
def law(q):return bool(base['epe']-q['epe']>=.020 and q['retention']-base['retention']>=-.03 and q['full_psnr']-base['full_psnr']>=-.10 and q['psnr']-base['psnr']>=-.10)
all_external=[q for k,q in methods.items() if k not in ('raw','S')]+list(legacy['methods'].values())+list(oracle['active_ideal_gyro_methods'].values())
qa=dict(frames=108,seeds=3,trajectories=9,matched_rgb_sha_checks=216,eligible_near_tracks=sum(r['tracking_support']['eligible'] for r in rows),all_frames_causal_IMU=True,archive_IMU_signatures='verified for all packets by evaluate.case_score',p50_ms_recorded_noisy_to_S=median(sd),p95_ms_recorded_noisy_to_S=q95(sd),gt_integrator_fixture=oracle['fixture'],external_quality_passes=sum(law(v) for v in all_external),causal_gyro_radiometric_gain_vs_S=gains,causal_gyro_radiometric_gates=gate,original_keras_max_abs={k:v['max_abs'] for k,v in parity.items()},**mapcounts)
assert all(x['valid'] for x in parity.values()) and legacy['all_unchanged_radiometric_and_raw_S_scores_exactly_equal'] and oracle['fixture']['all_values_identical']
write(P/'qa.json',qa)
legacytab=[]
for name,k in [('DeepBlind','blind'),('DeepGyro с доступным IMU','gyro')]:
    legacytab.extend([(name+', PNG 1.0.5',legacy['methods'][k]),(name+', PNG Keras 2.15',methods[k+'_author'])])
for tag,key in [('PNG 1.0.5','KerasPreprocessing105'),('PNG Keras 2.15','keras215')]:
    legacytab.append(('DeepGyro с идеальным гироскопом, '+tag,oracle['active_ideal_gyro_methods'][key]))
rev=methods['gtgyro_radiometric']
readme=f"""# Перенос опубликованных DeepBlind и DeepGyro на шумное видео Go2

**DeepGyro с реально доступным IMU даёт {fmt(gains['full_delta'])} дБ к нашему photon_s при сохранённой яркости. Ошибка сопровождения ближних точек возрастает на {fmt(-gains['epe_gain'],5)} px192.** Полученный выигрыш по PSNR удовлетворяет защитному порогу, а научный критерий требует уменьшить EPE хотя бы на 0,020 px192. Ни одна из проверенных сборок и конверсий не достигла всех порогов. Время расчёта сети DeepGyro на четырёх выделенных ядрах CPU составило {fmt(timing['gyro_forward_ms']['p95'],1)} мс по p95.

## Сравнение на одинаковых кадрах

Все методы получают один и тот же зарегистрированный 384×216 RGB после фотонного шума. Выдержка выбиралась в исходном физическом прогоне и совпадает для всех сравнений этого кадра. Буква S здесь обозначает восстановление photon_s на данном кадре. Сеть обработала каждое изображение отдельно без дообучения. В таблице абсолютная яркость сети переводится в уровни 0–255 с насыщением и округлением. {units} Сдвиг яркости измерен как средняя разность выходного RGB и резкого эталона в шкале 0–255. [Покадровые данные](scores/) · [Зарегистрированные результаты](results.json) · [Проверка координат идеального гироскопа](gyro-coordinate-audit.json)

{met_table(ordered)}

Для причинного DeepGyro относительно photon_s изменение удержания составляет {fmt(100*gains['retention_delta'])} процентного пункта, полноматричного PSNR +{fmt(gains['full_delta'],3)} дБ, crop8 +{fmt(gains['crop_delta'],3)} дБ. Шесть GS2 кадров дали {fmt(real['gs2_full_psnr_db'])} дБ против {fmt(base['gs2_full_psnr_db'])} у photon_s. На 102 остальных кадрах GS8 соответствующие значения {fmt(real['gs8_full_psnr_db'])} и {fmt(base['gs8_full_psnr_db'])} дБ. У каждого манёвра с короткой выдержкой GS2 есть только один такой кадр, поэтому раздельную 12-кадровую EPE для GS2 предъявить нельзя.

## Почему экспорт изображения меняет результат

Авторы нормируют RGB и две карты движения на 255. Их демонстрационный скрипт сохраняет выход через Keras array_to_img с автоматическим масштабированием изображения. До расчёта мы зафиксировали зарегистрированные варианты с абсолютным светом и с правилами Keras 2.15. По исходному коду версии Keras-Preprocessing 1.0.5 дополнительно воспроизвели современное публикации правило, сохраняющее положительный минимум до деления на максимум. Точную версию вспомогательного пакета в среде авторов релиз не закрепляет. У DeepBlind положительный минимум наблюдался на {legacy['range_positive_min']['blind']}/108 кадрах, у причинного DeepGyro на {legacy['range_positive_min']['gyro']}/108. Все показатели абсолютного варианта, raw и S при повторе совпали. [Код авторов](https://github.com/jannemus/DeepGyro/tree/65a0c8419a43373dc96a7159f19c00aa147632a3) · [Правило Keras-Preprocessing 1.0.5](https://github.com/keras-team/keras-preprocessing/blob/1.0.5/keras_preprocessing/image.py#L353-L364) · [Протокол и результаты дополнительной проверки](brightness-legacy.json)

{met_table(legacytab)}

## Данные, геометрия и причинность

Три начальных условия, на каждом три симуляционных маршрута Go2 с поворотом влево, вправо и удержанием курса. Взяты все кадры 36–47 девяти назначений. Шесть кадров №36 поворотных ветвей сняты с GS2, остальные 102 с GS8. Модель освещения соответствует 1000 фотоэлектронам при опорной экспозиции. Поза, глубина и резкий RGB служат оценщику. Для реального гироскопического конкурента использованы записи IMU 10 Гц с доставкой через 20 мс и проверенными SHA каждого пакета. Время измерения последнего доступного пакета отставало от конца выдержки на 20,67–117,67 мс. Ненулевую после округления карту получило {mapcounts['active_nonzero_causal']}/108 причинных входов. У старта сопровождения глубина ≤1 м. При общей поддержке {qa['eligible_near_tracks']} точек девяти 12-кадровым отрезкам дан одинаковый вес. Повторы одной начальной конфигурации зависимы, результаты характеризуют три разработческих сценария, внешние сети физически приводом здесь не управляли. [Дизайн и входные условия](DESIGN.md) · [Первичная регистрация](registration.sha256) · [Первичная статья](https://arxiv.org/abs/1810.00986)

При аудите нашли различие знака двух диагностических карт. В первоначальном results.json ключ gtgyro задаёт точное перемещение лучей неподвижной сцены, у этой версии абсолютные EPE {fmt(rev['epe'],5)} и PSNR {fmt(rev['full_psnr'],3)} дБ. В основной таблице выше «идеальный гироскоп» означает точное вращение в конвенции положительных угловых скоростей интегратора авторов. На контрольном постоянном вращении полученная карта совпала побитово с авторским интегратором на всех 384×216 пикселях и обеих компонентах. Наборы весов и обработка реального IMU во всех расчётах совпадают. [Описание и проверка конвенций](gyro-coordinate-note.md) · [Результат проверки](gyro-coordinate-audit.json)

## Вычислительное время и воспроизводимость

По 108 вызовов на сеть и тип входа, batch 1, FP32, единичный предварительный прогрев, четыре ядра CPU 26–29, порядок сетей чередовался. p50/p95 DeepBlind составили {fmt(timing['blind_forward_ms']['p50'],1)}/{fmt(timing['blind_forward_ms']['p95'],1)} мс, DeepGyro с причинным IMU {fmt(timing['gyro_forward_ms']['p50'],1)}/{fmt(timing['gyro_forward_ms']['p95'],1)} мс. Построение причинной карты дополнительно заняло {fmt(timing['causal_map_ms']['p50'],2)}/{fmt(timing['causal_map_ms']['p95'],2)} мс. Эти длительности охватывают только названные вычисления. Для масштаба интервал шумный RGB→готовый photon_s в журналах исходного стенда составил {fmt(median(sd))}/{fmt(q95(sd))} мс; для него использованы другие условия исполнения. Момент применения визуальной команды внешней сети здесь не измерялся. [Замеры](results.json) · [Проверка первичных журналов](qa.json)

Входы и веса защищены SHA-256. На одном заранее назначенном реальном кадре оригинальные модели Keras с теми же HDF5 дали максимальные абсолютные расхождения {parity['blind']['max_abs']:.2e} для DeepBlind и {parity['gyro']['max_abs']:.2e} для DeepGyro с FP32-переносом; зарегистрированная современная PNG-конверсия совпала побитово. Повторить можно из этой папки последовательностью evaluate.py, check_keras.py, brightness_legacy.py, verify_gyro_coordinates.py и report.py в проектном Python, с taskset -c 26-29 и описанными в DESIGN.md потоками. [Паритет Keras](parity/results.json) · [Архив официальных весов и инструкции авторов](https://github.com/jannemus/DeepGyro) · [Контрольные суммы](result-sha256.txt)
"""
(P/'README.md').write_text(readme)
