"""Compare measurements reconstructed from application ticks under the shared, preregistered denominator."""
from input_features import ROOT, read, np
import itertools
from pathlib import Path

def main():
    base=read(ROOT/"input-audit-result.json");train=read(ROOT/"input-audit-training.json")
    original=read(ROOT/"result.json");rows=[read(p) for p in sorted((ROOT/"input-audit-cases").glob("*.json"))]
    arms=("S","P","B","BP","AP","FP")
    assert len(rows)==60
    def fmt(x,prec=3):
        return "∞ (пропуск)" if x is None else f"{x:.{prec}f}".replace(".",",")
    def ci(v):
        return "не определён" if not v or any(x is None for x in v) else f"[{fmt(v[0],2)}; {fmt(v[1],2)}]"
    for k,ind in base["summary"].items():
        p=original["arms"][k]
        for independent,published in [('p95_planned_ms','p95_scheduled_ms'),('p95_observed_ms','p95_observed_ms'),('epe','epe'),('tracks','n_tracks'),
            ('retention','ret'),('full_db','full_db'),('crop_db','crop_db'),('within_period','in_period'),
            ('supported','supported'),('actual_stops','stops'),('p95_native_event_ms','native_event_p95_ms')]:
            if p[published] is None:assert ind[independent] is None
            else:assert abs(ind[independent]-p[published])<1e-7,(k,independent,p[published],ind[independent])
        for a,b in zip(ind["p95_host_event_bounds_ms"],p["host_event_p95_bounds"],strict=True):
            if a is None or b is None:assert a==b
            else:assert abs(a-b)<1e-7
    for q in rows:
        p=read(ROOT/"scores-live"/(q["name"]+".json"))["quality"]
        assert q['quality']['reference_sha']==p['reference_sha'] and q['quality']['eligible']==p['eligible']
        for m in ('raw','available'):
            for k in ('epe','retention','full_db','crop_db'):
                a=q['quality']['scores'][m][k];b=p['scores'][m][k]
                if a is None or b is None:assert a==b
                else:assert abs(a-b)<1e-7,(q['name'],m,k)
    out=["# Независимая проверка входов оптики и применения кадров","",
     f"**Подтверждены все {base['verified']} назначений и {base['exact_preparations']} решений о выдержке.** Проверены {base['acks']} полных изображений, доступных при записи команды, и {base['actor_ticks']} физических 12D-применений. На обоих контрольных кадрах каждого исполнения полные повторные GS-интегралы, raw и результат Photon совпали с архивом побитово. На интервале 36–47 независимо воспроизведены EPE, удержание и PSNR для исходного и улучшенного кадра во всех 60 случаях. Среди 54 STOP все шесть сборок пропустили один и тот же правый манёвр; во всех шести контрольных GO ложного торможения не было. На запланированных STOP-кадрах качественный порог +0,020 px и временной порог 5 мс одновременно не выполнила ни одна сборка. [Протокол](INPUT_AUDIT_PROTOCOL.md) · [Сводка независимого расчёта](input-audit-result.json) · [Подробные 60 записей](input-audit-cases/)",
     "","## Доступность","",
     "| Сборка | Наблюдения оптики | Получает preview | Число значений (пакетов) на прогон |",
     "|---|---|---|---|"]
    names={"imu":"IMU","joint":"измеренные q и dq","stance":"силы четырёх опор","cmd":"выданные скорости корпуса","target":"выданные 12 уставок"}
    for k in arms:
        q=next(x for x in rows if x['arm']==k);signals=q['signals']
        out.append(f"| {k} | "+", ".join(names[n] for n in signals)+" | "+("да" if q['receipt'] is not None else "нет")+" | "+", ".join(f"{n} {v}" for n,v in signals.items())+" |")
    out+=["","Полный оптический журнал каждого входного канала совпал по времени измерения, доступности и SHA со значениями нативной 200-Гц физики или 50-Гц выдачи. Силы контактов доставлялись внутри telemetry. Отдельный callback поз стоп ни разу не вызывался. В B/BP/AP присутствует ноль callbacks с измерениями; опубликованный путь вызова HostRecorder опускает сенсорный callback и убирает гироскоп из вызова камеры. Поза камеры используется для формирования синтетического RGB. Код выбора выдержки, расчёта motion-карты и детектора в этих сборках эту позу не читает. В AP и FP обработанные 12 уставок совпадают как с поданной целью, так и с физической целью сустава на следующем шаге. Они могут неявно содержать реакцию двигательного актора на состояние робота. Название «только команды» здесь относится к прямым входам зрительной головы. Модули рендера и зрительного контроллера работают в одном процессе. Проверка относится к фактическим вызовам программы и её журналам. [Проверенные возможности](input-capabilities.json)",
      "","План yaw был фактически передан через раздельные неименованные неблокирующие pipes моторному потребителю во всех 60 случаях, а зрительному — только у P/BP/AP/FP. Проверены состав получателей, содержимое и SHA сообщения, время выдачи, чтения и оптического программирования; сигнал STOP в пакет не входит. Сводки хешей и actual frame_id приведены по каждой записи.",
      "","## Калибровка на TRAIN","","| Голова | Порог, px | Выбрано GS2 из 160 | Сколько других решений при строгом 50-Гц порядке с исходным порогом |","|---|---:|---:|---:|"]
    for k,x in train["thresholds"].items():out.append(f"| {k} | {fmt(x['published_threshold'],6)} | {x['short']} | {x['changed_shutters_at_original_threshold']} |")
    out+=["",f"Все четыре обучающих порога воспроизвелись на 160 центрах 40 маршрутов. В {train['locks_coincident_with_motor_issue']} центрах время решения совпало с очередной выдачей моторной команды. В обучающем файле этой команде уже присвоено available_s=lock, тогда как в реальном нативном порядке вызовов подготовка конкретного кадра заканчивается перед выдачей следующей команды с тем же временем симулятора. В AP один тренировочный пример меняет выдержку при буквальном воспроизведении порядка вызовов. При повторном вычислении критерия все четыре оптимальных порога сохранились. В live подтверждены {base['same_tick_actual_order']} соответствующих пар реальных host timestamp для голов с доступом к командам. В {base['planner_diff_inclusive']} из них преждевременное включение команды изменило бы оценку. [Проверка калибровки и весов](input-audit-training.json)",
      "", "## Кадры, задержка и трекинг","","В таблице по каждой сборке 9 запланированных STOP и 918 центров. p95 рассчитан по собственному актуаторному ACK от запланированного и наблюдённого центра. Если STOP не дошёл до актуатора, его задержка остаётся неограниченной для p95 по 9 событиям. Числа EPE относятся к 12 кадрам перед событием, при ширине 192.",
      "","| Сборка | В срок 33,33 мс | p95 от плана / от наблюдаемого центра, мс | Подтверждённый STOP | p95 event→motor, мс | EPE, px | Удержание | Полный PSNR, дБ |",
      "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for k in arms:
        a=base['summary'][k];out.append(f"| {k} | {a['within_period']}/918 | {fmt(a['p95_planned_ms'],2)} / {fmt(a['p95_observed_ms'],2)} | {a['actual_stops']}/9 | {ci(a['p95_host_event_bounds_ms'])} | {fmt(a['epe'],5)} | {fmt(a['retention'],4)} | {fmt(a['full_db'],3)} |")
    out+=["","| Сравнение | Выигрыш scheduled p95, мс | Выигрыш observed p95, мс | Выигрыш EPE, px | Одновременно ≥5 мс и ≥0,020 px по средним |",
          "|---|---:|---:|---:|---|"]
    for candidate,baseline in (("B","S"),("BP","B"),("BP","S"),("AP","BP"),("P","S"),("FP","S"),("FP","P")):
        a,b=[base["summary"][k] for k in (candidate,baseline)]
        ds=b["p95_planned_ms"]-a["p95_planned_ms"];do=b["p95_observed_ms"]-a["p95_observed_ms"];de=b["epe"]-a["epe"]
        out.append(f"| {candidate} против {baseline} | {fmt(ds,3)} | {fmt(do,3)} | {fmt(de,5)} | "+("да" if ds>=5 and do>=5 and de>=.020 else "нет")+" |")
    early=sum(len(q['late_map_host']) for q in rows)
    missing=[q['name'] for q in rows if q['stim']=='stop' and q['first_stop'] is None]
    out+=["","На двух контрольных кадрах выбор GS2 у девяти STOP-назначений каждой сборки распределился следующим образом.",
          "","| Сборка | GS2 на 36 | GS2 на 47 | GS2 среди 918 |","|---|---:|---:|---:|"]
    for k in arms:
        trials=[q for q in rows if q["arm"]==k and q["stim"]=="stop"]
        out.append(f"| {k} | {sum(q['ms'][36]==2 for q in trials)} | {sum(q['ms'][47]==2 for q in trials)} | {sum(sum(x==2 for x in q['ms']) for q in trials)} |")
    out+=["",f"При независимом сравнении меток native плановый выбор всегда выполнялся до открытия. На наблюдаемых host-часах {early} из 6120 карт достигли готовности при или после интерполированного открытия. Зарегистрированные подмены при просроченном программировании — {sum(len(q['fallback']) for q in rows)}. Полные SHA, выдержки, sharp/clean-контроли, full/crop8 PSNR кадров 36 и 47 доступны в frame_probes каждой записи.",
      "",f"Набор включает три исходных состояния с левым, правым и прямым ходом. Пропусков настоящего STOP: {len(missing)} из 54; список: "+", ".join(missing)+". Для этого режима задержка от события до привода у пропущенных событий не определена. Такое наблюдение важно для физической оценки даже при доставленных кадрах.",
      "","До открытия нового сравнения на прежней трассе был сохранён исходный отказ утверждения, требовавшего обязательного распознавания STOP независимо от видимости. Раздельно проверены целостность, доставленная информация и фактический успех торможения. Первичная ошибка поля stance_callbacks в основном скорере и поправки отражены его автором отдельно. [Архивная контрольная трасса](input-audit-recovery/ARCHIVED_CASE.md) · [Примечание к основному скореру](SCORER_NOTE.md) · [Пломба аудита](INPUT_AUDIT.sha256)",""]
    (ROOT/"INPUT_AUDIT.md").write_text("\n".join(out))

if __name__=="__main__":main()
