import argparse
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parent
ARM=("Sm6x","Pm6x")
MODES=("raw","Photon","absolute","legacy_png","modern_png")
METRICS=("epe","retention","full_db","crop_db")
LABEL={"raw":"Исходный RGB","Photon":"Полученный Photon+S","absolute":"DeepBlind, абсолютный RGB",
       "legacy_png":"DeepBlind, PNG Keras 1.0.5","modern_png":"DeepBlind, PNG Keras 2.15"}
def sh(arm):return "S" if arm=="Sm6x" else "P"
def label(k):
    a,m=k.split("/");return sh(a)+" · "+LABEL[m]
def num(x,i=5):return "—" if x is None else f"{x:.{i}f}".replace(".",",")
def ci(x,scale=1,i=4):
    if x["ci95"] is None:return "—"
    return "["+"; ".join(num(scale*k,i) for k in x["ci95"])+"]"
def m(val,k):
    x=val[k]["mean"]
    return num(100*x if k=="retention" and x is not None else x,{"epe":5,"retention":2,"full_db":3,"crop_db":3}[k])
def effect_rows(d,comparisons):
    data=[]
    for a,b in dict.fromkeys(comparisons):
        v=d["comparisons"][a+" vs "+b];n=v["epe"]["n"]
        data.append(f"| {label(a)} к {label(b)} | {n}/12 | {m(v,'epe')} {ci(v['epe'])} | {m(v,'retention')} {ci(v['retention'],100,2)} | {m(v,'full_db')} {ci(v['full_db'],1,3)} | {m(v,'crop_db')} {ci(v['crop_db'],1,3)} |")
    return data

def main(out):
    d=json.loads((out/"results.json").read_text())
    machine=json.loads((out/"outputs"/"implementation.json").read_text())
    l=d["latency"];vs=d["comparisons"];strong=d["strongest_S"]
    headline=vs["Pm6x/Photon vs Sm6x/absolute"]
    base=vs["Pm6x/Photon vs "+strong]
    n=headline["epe"]["n"]
    lines=["# Авторская DeepBlind на реальных входах ускоренной камеры Go2 в симуляторе","",
           f"На тех же 12 стартовых состояниях сравнили два входа в камеру. S задаёт выдержку по последним доступным датчикам, P может дополнительно укоротить её по заранее выданному плану поворота. "
           f"Оба фактически использованных роботом восстановления основаны на Photon с общей сенсорной поправкой. Авторская DeepBlind получает единственный сырой RGB каждой сборки. "
           f"По {n} маршрутам с общими ближними опорами P/Photon относительно S/DeepBlind с сохранением абсолютного диапазона даёт выигрыш в EPE **{m(headline,'epe')} px192** (95%-й описательный интервал {ci(headline['epe'])}), изменение удержания **{m(headline,'retention')} п.п.**, "
           f"полного и crop8 PSNR **{m(headline,'full_db')} / {m(headline,'crop_db')} дБ**. Фотометрия охватывает все маршруты.",
           "",f"Сильнейший по наблюдаемой EPE вариант с сенсорным затвором — **{label(strong)}** среди raw, Photon и радиометрической DeepBlind. "
           f"Ранжирование построено на самой этой выборке. Формальный перенос на новую популяцию нуждается в новых маршрутах.",
           "","## Выходы при одинаковом входном RGB","",
           "| Выдержка и обработка | EPE, px192 ↓ | Удержание, % ↑ | Полный PSNR, дБ ↑ | Crop8 PSNR, дБ ↑ |",
           "|---|---:|---:|---:|---:|"]
    for a in ARM:
        for mode in MODES:
            key=a+"/"+mode;v=d["absolute"][key]
            lines.append("| "+label(key)+" | "+" | ".join(m(v,k) for k in METRICS)+" |")
    lines+=["","Пары ниже используют один и тот же набор sharp-проекций. Положительный выигрыш в EPE означает меньшую ошибку первого варианта. Положительное изменение удержания или PSNR означает преимущество первого варианта. Для EPE и удержания исходы без поддержанных точек пустые. Для PSNR используются все f36…47. Интервалы построены по независимым стартовым состояниям.",
            "","| Сравнение | Опоры | Выигрыш EPE, px192, 95% | Изм. удержания, п.п., 95% | Полный PSNR, дБ, 95% | Crop8 PSNR, дБ, 95% |",
            "|---|---:|---:|---:|---:|---:|"]
    pairs=[(a+"/absolute",a+"/"+p) for a in ARM for p in ("Photon","raw")]
    pairs += [("Pm6x/"+m,"Sm6x/"+m) for m in ("raw","Photon","absolute")]+[("Pm6x/Photon","Sm6x/absolute"),("Pm6x/absolute",strong),("Pm6x/Photon",strong)]
    lines+=effect_rows(d,pairs)
    v=headline["epe"]["mean"]
    if v is not None:
        lower=(v*n-2*(12-n))/12;upper=(v*n+2*(12-n))/12
        lines+=["",f"Если рассматривать все 12 назначений и для непокрытых допустить любую разность конечных ошибок в пределах ±2 px192, средний выигрыш P/Photon к S/DeepBlind может лежать от {num(lower)} до {num(upper)} px192. Это диапазон неопределённости от непокрытых окон."]
    avg=base["epe"]["mean"]
    ok=avg is not None and avg>=.020 and base["retention"]["mean"]>=-.03 and base["full_db"]["mean"]>=-.10 and base["crop_db"]["mean"]>=-.10
    lines+=["",f"Совместный критерий по точечным оценкам для P/Photon относительно {label(strong)} {'выполнен' if ok else 'не выполнен'}: "
            "требуется выигрыш EPE ≥0,020 px192, удержание допускает падение до 3 п.п., полный и crop8 PSNR — до 0,10 дБ. В этой ветви проекта опубликованному методу не приписывается приводное событие.",
            "","## Маршруты и повторяющиеся кадры","",
            f"Всего 24 назначенных окна и 288 вызовов сети. Внутри {d['common_geometry_routes']}/12 пар геометрия камер и время всех 12 центров равны. "
            f"На {d['supported_common_routes']}/12 маршрутах доступны {d['common_tracks']['eligible']} общих геометрически видимых ориентиров глубиной до 1 м, удержанных LK на резком эталоне. "
            f"В {d['same_raw_pairs']} из 144 пар варианты S и P получили идентичные байты RGB. Среди 288 фактически обработанных входов {d['unique_raw_images']} уникальных RGB-хешей. "
            "Две обработки одинакового входа не создают дополнительных наблюдений точности. Одна статистическая единица — начальное состояние. При сравнении условной EPE разные поддержанные маршруты весят одинаково.",
            "","| Маршрут | Исходных углов / видимых / пригодных общих точек | Попарно равных сырых кадров / 12 |",
            "|---|---:|---:|"]
    for route,row in d["route_results"].items():
        a=row["arms"]["Sm6x"]
        stat=f"{a['candidates']} / {a['visible']} / {a['eligible']}" if row["common_geometry"] else "разные позы"
        lines.append(f"| {route} | {stat} | {row['identical_raw_frames']} |")
    lines+=["","## Скорость независимой цифровой обработки","",
          f"Оригинальные HDF5-веса работали в проверенном FP32-переносе на одном E-ядре Intel Core i9-14900KF (CPU24, один поток, batch=1, Torch {machine['torch']}). Перед измерениями сделан один синтетический прогрев. "
          f"На 288 фактических вызовах прямой проход занял p50 **{num(l['forward_ms']['p50'],1)} мс**, p95 **{num(l['forward_ms']['p95'],1)} мс**. От готового в памяти RGB до готового в памяти радиометрического uint8 результата — p50 **{num(l['digital_ms']['p50'],1)} мс**, p95 **{num(l['digital_ms']['p95'],1)} мс**. "
          "На этой конфигурации p95 цифровой обработки превышает кадровый период 30 Гц в "+num(l['digital_ms']['p95']/(1000/30),1)+" раза. Графический ускоритель в проверке не использовался. Сравнивать эти времена непосредственно с возрастом кадров P/S от центра до записи приводов нельзя. Для DeepBlind нет заново полученной моторной квитанции, STOP-реакции или физически измеренного дедлайна.",
          "","## Что именно воспроизведено","",
          "Полная авторская U-Net получает нормированный RGB. Веса DeepBlind загружены из HDF5 и не обучались на Go2. Для фиксированной радиометрии выход клиппируется к диапазону [0,1] и округляется к uint8. В авторской демонстрации результат сохраняется через Keras array_to_img с покадровым масштабированием. "
          "В пакете команды используется проверенный SHA официального HDF5 и воспроизводятся обе известные конверсии. Историческая версия Keras-Preprocessing 1.0.5 сдвигает минимум только для отрицательных значений, тогда как Keras 2.15 всегда вычитает минимум. Авторский релиз не закрепляет версию этой вспомогательной библиотеки. Предыдущая проверка на общем эталонном кадре против исходной Keras дала максимальное абсолютное расхождение FP32 4,77×10⁻⁷. "
          "[Gyroscope-Aided Motion Deblurring with Deep Networks](https://arxiv.org/abs/1810.00986) · [Код авторского запуска](https://github.com/jannemus/DeepGyro/blob/65a0c8419a43373dc96a7159f19c00aa147632a3/deepblind.py) · [Проверка переноса против Keras](../north-star-preview-external-v1/parity/results.json)",
          "","Оптика построена из физических поз исходной записи 200 Гц и штатного рендера. Контроль SHA связывает каждый raw с камерой, каждый Photon с реально полученным приводом RGB, каждое предсказание с конкретным raw. Значения EPE, удержания и обеих PSNR для raw и Photon воспроизведены на всех 24 окнах относительно уже опубликованного покадрового аудита.",
          "","[Регистрация до инференса](REGISTRATION.md) · [Код инференса](infer.py) · [Покадровые результаты](frames.csv) · [Результаты по маршрутам](routes.csv) · [Все парные интервалы](results.json) · [Независимый пересчёт](checks.json) · [Воспроизведение](reproduce.sh)"]
    if (out/"parity.json").is_file():
        chk=json.loads((out/"parity.json").read_text())
        lines+=["",f"На первом новом кадре f36 маршрута {chk['route']} независимый процесс также воспроизвёл SHA всего FP32-предсказания DeepBlind. "
               f"Оригинальная TensorFlow/Keras {chk['tf']} при тех же HDF5-весах отличается от переноса максимум на {chk['max_abs']:.3g} в нормированных единицах. В абсолютном uint8 изменились {chk['radiometric_uint8_different']} из {chk['channels']} каналов, максимальное расхождение в уровнях uint8 равно {chk['radiometric_uint8_max_level']}. "
               "[Технический протокол](PARITY.md) · [Результат Keras](parity.json)"]
    (out/"README.md").write_text("\n".join(lines)+"\n")


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--out",type=Path,default=ROOT);main(p.parse_args().out)
