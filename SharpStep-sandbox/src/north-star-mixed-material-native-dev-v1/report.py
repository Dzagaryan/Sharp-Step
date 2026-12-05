import json
from collections import Counter
from pathlib import Path

R=Path(__file__).resolve().parent


def render():
    v=json.loads((R/"results.json").read_text())
    old,new=(v["by_arm"][x] for x in ("P0","M0"))
    colored=[p for p in v["pairs"] if p["color"]!="none"]
    comp=[p for p in colored if p["native_gain_ms"] is not None]
    groups=Counter("earlier" if p["native_gain_ms"]>1e-6 else "late" if p["native_gain_ms"]< -1e-6 else "same" for p in comp)
    index={(r["route"],r["color"],r["arm"]):r for r in v["runs"]}
    def fmt(val,n=2):
        return "—" if val is None else f"{val:.{n}f}"
    strict=[p for p in comp if p["same_physics_until_earliest_event"]]
    wins_strict=sum(p["native_gain_ms"]>1e-6 for p in strict)
    isolation=0
    for p in comp:
        if p["native_gain_ms"]<=1e-6:continue
        a=[index[p["route"],p["color"],arm]["first_signs_on_identical_received_rgb"] for arm in ("P0","M0")]
        if all(x["M0"] and x["P0"] and x["M0"]["sign"]==x["P0"]["sign"]==p["color"] and
               x["M0"]["tick"]<x["P0"]["tick"] for x in a):isolation+=1
    state=v["paired_by_route"]["native_gain_ms"];ci=state.get("paired_t_interval_descriptive")
    lines=["# Время реального поворота по неполной выдержке",
           "",
           f"На четырёх ранее не использованных стартовых состояниях при общей GS8 смешанный декодировщик M правильно запустил поворот в {new['colored_correct']}/8 цветовых событий, прежний P — в {old['colored_correct']}/8. На контрольной повторной записи оранжевого ложных реакций у M {4-new['neutral_quiet']}/4, у P {4-old['neutral_quiet']}/4. Из восьми пар M реально отработал раньше в {groups['earlier']}, одновременно в {groups['same']}, позже в {groups['late']}; неполных сравнений {8-len(comp)}. Для обоих методов подтверждены 12D актора, суставные цели и первая верная замена yaw корпуса на ±0,30 рад/с в двух последовательных тактах. Пилотные две поездки 04 в эти числа не входят.",
           "",
           "| Новый старт | Цвет | Источник P / M (кадр) | Новых отсчётов P / M из 24 | Моторный такт P / M | Задержка от смены P / M, мс симуляции | Выигрыш M на host, мс | Общая физическая история до первого действия |",
           "|---|---|---|---|---|---|---:|---|"]
    for p in colored:
        a,b=[index[p["route"],p["color"],k] for k in ("P0","M0")]
        pair=lambda key:f"{a[key]} / {b[key]}"
        acts=lambda r:r["action_ticks"][0] if r["action_ticks"] else "—"
        lines.append(f"| {p['route'][-2:]} | {p['color']} | {pair('source_frame')} | {pair('new_subsamples')} | {acts(a)} / {acts(b)} | {fmt(a['native_latency_ms'],0)} / {fmt(b['native_latency_ms'],0)} | {fmt(p['host_gain_ms'])} | {'да' if p['same_physics_until_earliest_event'] else 'нет'} |")
    lines += ["",
              f"По {state['n']} полным независимым состояниям среднее парное преимущество моторного ответа — {fmt(state['mean'])} мс. Границы обычного описательного 95% t-интервала по средним состояний — {fmt(ci[0])} и {fmt(ci[1])} мс." if ci else "Поддержка для парного интервала недостаточна.",
              "",
              f"В {len(strict)} из {len(comp)} цветовых пар до первого события совпадала вся зарегистрированная физическая история. В этой подгруппе M опередил P в {wins_strict} случаях. На остальных путях фактическое время опроса и арбитраж кадров могли изменить историю походки заранее. В {isolation} из {groups['earlier']} выигрышей обе альтернативы дополнительно применены к одним и тем же фактически полученным пикселям каждого из двух проездов: строго более раннее верное распознавание M сохранялось на обеих записях. Этот дополнительный пересчёт оценивает источник оптической информации. Физическое время берётся только с собственного привода каждой сборки.",
              "",
              "| Сборка | Технически пригодны | FPS, диапазон | RTF, диапазон | Принято / запланировано | p95 центра→привод на 60 основных, мс | p95 на всех 72, мс | p95 хвоста, мс |",
              "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for name,r in (("P",old),("M",new)):
        span=lambda key:"…".join(fmt(x,4) for x in r[key]["range"])
        lines.append(f"| {name} | {r['qualified']}/{r['n']} | {span('fps')} | {span('rtf')} | {r['all_receipts']}/{r['all_frames']} | {fmt(r['primary_age_q95'])} | {fmt(r['full_age_q95'])} | {fmt(r['tail_age_q95'])} |")
    counts={arm:sum(x["primary_fresh_under_one_period"] for x in v["runs"] if x["arm"]==arm) for arm in ("P0","M0")}
    cost={arm:sum(x["decode_p95_ms"] for x in v["runs"] if x["arm"]==arm)/12 for arm in ("P0","M0")}
    common=[p for p in v["pairs"] if p["same_inputs_exact_paired_optical_prefix_frames"]>0]
    n=sum(p["same_inputs_exact_paired_optical_prefix_frames"] for p in common)
    full=max(abs(p["prefix_full_gain_db"]) for p in common)
    crop=max(abs(p["prefix_crop_gain_db"]) for p in common)
    lines += ["",
              f"Декодирование занимало в среднем по маршрутным p95 {cost['P0']:.3f} мс у P и {cost['M0']:.3f} мс у M. В предел одного видеопериода 33,33 мс попали {counts['P0']}/720 основных P и {counts['M0']}/720 основных M. По четырём состояниям среднее преимущество момента целевой реакции на часах компьютера — {fmt(v['paired_by_route']['host_gain_ms']['mean'])} мс.",
              "",
              f"До первого физического расхождения подтверждены {n} общих кадров. На этих префиксах максимальная абсолютная разница средних PSNR полной сцены и crop8 между P и M равна {full:.6f} и {crop:.6f} дБ. У обеих сборок одна и та же оптика и один Photon. После развилки PSNR каждой ветви сопоставляется с резким рендером её собственной позы. В results.json сохранены показатели каждого из 24 путей, первые отличия физического состояния и покадровые времена.",
              "",
              "Возраст включает все запланированные кадры, пропуск получает +∞. Использован эмпирический квантиль с округлением ранга вверх (inverted CDF). Начало от штатного центра взято по интерполяции двух физических 200-Гц отметок на часах хоста. Для каждого старта красный и зелёный — парные реализации с одними начальными условиями. Единицей статистической независимости остаётся стартовое состояние. Критерий ≥95% индивидуальных сроков кадров и вклад выданных команд требуют других вмешательств.",
              "",
              "[Регистрация](REGISTRATION.md) · [Все назначения](design.json) · [Числители, моменты, возраст и оптика](results.json) · [Предшествующий архивный опыт](../north-star-mixed-material-rgb-dev-v1/README.md) · [Отдельная оптическая сверка](../north-star-mixed-material-native-optics-dev-v1/README.md)"]
    return "\n".join(lines)+"\n"


if __name__=="__main__":
    print(render(),end="")
