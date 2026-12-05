from hashlib import sha256
import json
from pathlib import Path
ROOT=Path(__file__).resolve().parent
read=lambda p:json.loads(p.read_text())
case=next((ROOT/"profile/1000/cases").glob("*/finished.txt")).parent
score=read(next((ROOT/"profile/scores").glob("*.json")))
rows=read(case/"cpu-profile.json")
s=sum(rec["self_s"] for rec in rows)
def lookup(origin,name):
    hits=[v for v in rows if v["source"].endswith(origin) and v["name"]==name]
    assert len(hits)==1,(origin,name)
    return hits[0]
targets=[
    ("Шаг среды Isaac Lab, вся политика и физика","manager_based_rl_env.py","step"),
    ("Нативный callback собирателя физики и изображения","north-star-turn-stop-native-v1/collect.py","sample"),
    ("Обновление подсистем сенсоров, недействительные буферы","sensor_base.py","_update_outdated_buffers"),
    ("Актуализация буфера IMU","imu.py","_update_buffers_impl"),
    ("Актуализация контактов","contact_sensor.py","_update_buffers_impl"),
    ("Обновление сцены","interactive_scene.py","update"),
    ("Стадия симулятора PhysX","builtin","<built-in method omni.physx.bindings._physx.simulate>"),
    ("Получение результатов PhysX","builtin","<built-in method omni.physx.bindings._physx.fetch_results>"),
    ("Выдача данных в симулятор","interactive_scene.py","write_data_to_sim"),
    ("Главный поток камеры с подготовкой и передачей поз в рендер","north-star-window-live-v1/system.py","sample"),
]
selected=[(label,lookup(origin,name)) for label,origin,name in targets]
fmt=lambda x,d=3:f"{x:.{d}f}".replace(".",",")
p=score["capability"]
lines=["# Где тратится время на настоящем 1000-Гц проходе","",
 f"Проверен дополнительный STOP с сенсорной сборкой на состоянии 01 и полным оптическим трактом. "
 f"В профилируемом процессе за 3,48 с нативного движения получены {p['native']['physics_samples']} настоящих поз PhysX, "
 f"{p['native']['actuations']} записей актора и {p['acks']}/102 полных кадров. Монотонный FPS под профилировщиком — {fmt(p['fps'],2)}. "
 "Без инструментирования те же 1000-Гц S и P давали 20,18 и 20,13 FPS. Время относится только к основному потоку исполнения. "
 "Фоновые ядра экспозиции, шума и Photon отсюда напрямую не наблюдаются.",
 "",f"Из {fmt(s)} с эксклюзивного времени вызовов главного потока на измерительном интервале большую долю занимает "
 "синхронный callback сбора данных после каждого шага физики. Там одновременно выполняются обновление сцены, чтение сенсоров, "
 "преобразования поз, запись истины тела и передача уже доступных данных камере. Вложенное время содержит дочерние вызовы и не суммируется между строками.",
 "", "| Операция | Вызовы | Полное время с дочерними, с | Собственное время, с | Доля собственного времени главного потока, % |",
 "|---|---:|---:|---:|---:|"]
for name,v in selected:
    lines.append(f"| {name} | {v['calls']} | {fmt(v['inclusive_s'])} | {fmt(v['self_s'])} | {fmt(100*v['self_s']/s,1)} |")
lines+=["", "В отдельной нативной физической калибровке без получения RGB медианный коэффициент симуляция/стенные часы на участке движения 1,20–1,80 с "
 "равен 0,820 при 1000 Гц. Ни одна из двенадцати доз этого состояния в той конфигурации не достигла 1,0. Дозы выполнялись четырьмя физическими процессами на отдельных ядрах. "
 "В рабочем полном проходе 500 Гц в основной серии выдержали 30 FPS, а при 1000 Гц сокращение последней порции света уступило по величине стоимости дополнительных шагов и синхронного сбора состояния.",
 "",f"Независимо восстановлены {score['acquisition']['optical_samples']} световых подвыборок, {score['acquisition']['exact_linear']} полной линейной яркости, "
 f"{score['acquisition']['exact_raw']} шумных RAW и {score['post_replayed']} завершённых кадров POST. Фактическое движение совпало по всем хешам с новой 1000-Гц физической дозой — {'да' if score['exact_twin'] else 'нет'}. "
 "Квалификация и первичные результаты основной серии сохраняют исходный независимый набор из 22 потоков.",
 "", "[Регистрация этой диагностики](PROFILE.md) · [Основная серия и ограничения времени](README.md) · "
 f"[Все затраты профилировщика](profile/1000/cases/{case.name}/cpu-profile.json) · [Покадровая воспроизводимость](profile/scores)"]
(ROOT/"PROFILE_RESULTS.md").write_text("\n".join(lines)+"\n")
labels=["native-clock.npz","identity.json","bus.json","body-truth.npz","actual-actions.npz","physics-colliders.json","physics/metadata.json",
 "physics/trajectory.npz","started.txt","finished.txt","acquisition-evidence.json","wall-clock.json","wall-clock.npz","controller.json",
 "vision/poll-events.json","vision/motor-rgb.npz","vision/camera.json","vision/camera.npz","vision/optical-ingress.json","vision/centers.npz",
 "vision/exposure-clock.npz","cpu-profile.json"]
paths=[case/p for p in labels]+[next((ROOT/"profile/scores").glob("*.json"))]
(ROOT/"profile-records.sha256").write_text("".join(sha256(p.read_bytes()).hexdigest()+"  "+str(p.relative_to(ROOT))+"\n" for p in sorted(paths)))
