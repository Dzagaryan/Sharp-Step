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
assert score["exact_twin"]
prior_dir=ROOT.parent/"north-star-fast-native-clock-dev-v1"
prior_case=next((prior_dir/"profile/1000/cases").glob("*/finished.txt")).parent
prior=read(prior_case/"cpu-profile.json")
total_old=sum(v["self_s"] for v in prior)
lines=["# Изменение стоимости callback на 1000 Гц","",
    "По одному дополнительному инструментированному прогону S на одинаковом движении. "
    "При профилировании основного потока учитываются вложенные вызовы и ожидания. Полные времена разных строк пересекаются.",
    "",f"За 3,48 с физического движения суммарное время основного потока в двух профилях {total_old:.3f} → {s:.3f} с. "
       f"В новом сохранены {score['capability']['native']['physics_samples']} настоящих поз, 174 движения актора, {score['capability']['acks']} прочитанных RGB. "
       f"Независимо перепроверены {score['acquisition']['optical_samples']} подвыборок, {score['acquisition']['exact_raw']} RAW и {score['post_replayed']} цифровых кадров. "
       f"Совпадение физического двойника подтверждено во всех шести сохраняемых каналах.",
    "", "| Операция | Прежние вызовы | Текущие вызовы | Прежнее полное, с | Текущее полное, с | Прежнее собственное, с | Текущее собственное, с |",
    "|---|---:|---:|---:|---:|---:|---:|"]
for label,origin,name in targets:
    a,=(v for v in prior if v["source"].endswith(origin) and v["name"]==name)
    b=lookup("lean_collect.py" if origin.endswith("/collect.py") else origin,name)
    lines.append(f"| {label} | {a['calls']} | {b['calls']} | {a['inclusive_s']:.3f} | {b['inclusive_s']:.3f} | {a['self_s']:.3f} | {b['self_s']:.3f} |")
lines.extend(["","Источник FPS и критериев допуска — отдельные непрофилированные шесть проходов. Время независимых потоков рендера, шума и Photon сюда не входит.",
    "", "[Протокол профилирования](PROFILE.md) · [Основные результаты](README.md) · [Все зарегистрированные вызовы](profile/1000/cases/acquisition-confirm-01-left-Sx-stop/cpu-profile.json)"])
(ROOT/"PROFILE_RESULTS.md").write_text("\n".join(lines)+"\n")
labels=["native-clock.npz","identity.json","bus.json","body-truth.npz","actual-actions.npz","physics-colliders.json","physics/metadata.json",
 "physics/trajectory.npz","started.txt","finished.txt","acquisition-evidence.json","wall-clock.json","wall-clock.npz","controller.json",
 "vision/poll-events.json","vision/motor-rgb.npz","vision/camera.json","vision/camera.npz","vision/optical-ingress.json","vision/centers.npz",
 "vision/exposure-clock.npz","cpu-profile.json"]
paths=[case/p for p in labels]+[next((ROOT/"profile/scores").glob("*.json"))]
(ROOT/"profile-records.sha256").write_text("".join(sha256(p.read_bytes()).hexdigest()+"  "+str(p.relative_to(ROOT))+"\n" for p in sorted(paths)))
