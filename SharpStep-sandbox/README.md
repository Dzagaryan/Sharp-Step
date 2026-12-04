# Изолированные проверки SharpStep

В этом каталоге хранятся скрипты проверки и новые результаты. Офлайн-прогон читает конвертер, baseline и архив ходьбы из существующего workspace и создаёт новый каталог внутри `runs/` при каждом запуске.

## Офлайн-прогон

Из корня `humanoid_ws` запустите скрипт с Python, в котором установлен NumPy. При необходимости укажите путь к интерпретатору через `PYTHON_BIN`.

```bash
bash projects/SharpStep-sandbox/run_offline.sh
```

В каталоге, который выведет скрипт, будут лог `walk.jsonl`, метаданные и `baseline.json`. Контрольный результат для архивного клипа — 77 поз и 73 момента прогноза на каждом горизонте. [Исходные результаты](../SharpStep/runs/amp_humanoid_walk/baseline.json)

## Проверка Docker и GPU

Из обычного терминала Ubuntu на лабораторном ПК запустите проверку состояния. Она показывает GPU, контейнеры Isaac Lab и имеющиеся локальные образы.

```bash
bash projects/SharpStep-sandbox/check_runtime.sh status
```

Когда GPU и Docker доступны, подставьте название и тег конкретного локального образа из вывода. Например, если в списке есть `isaac-lab-base:latest`:

```bash
bash projects/SharpStep-sandbox/check_runtime.sh gpu isaac-lab-base:latest
```

Скрипт запускает только `nvidia-smi -L` в одноразовом контейнере. Он использует локальный Docker и уже имеющийся образ, отключает сеть и запускает контейнер без подключения каталогов workspace. Вывод модели GPU внутри контейнера подтверждает проброс устройства.

## Проверка PhysX

`check_isaac.py` запускает Isaac Sim без окна и проверяет падение куба за 20 шагов PhysX на GPU. Сцена создаётся из примитивов, поэтому тест обходится без загрузки моделей и весов. Команда использует принятие лицензии из действующей лабораторной конфигурации, подключает только скрипт на чтение и ограничивает время выполнения 75 секундами до сигнала завершения.

```bash
image=isaac-lab-base-humanoids-1000-b55f8890:latest
docker run --rm --pull=never --network=none --gpus device=0 --shm-size=512m \
  --env ACCEPT_EULA=Y --env NVIDIA_DRIVER_CAPABILITIES=all \
  --mount "type=bind,source=$PWD/projects/SharpStep-sandbox/check_isaac.py,target=/check_isaac.py,readonly" \
  --entrypoint /usr/bin/timeout "$image" \
  --kill-after=10s 75s /isaac-sim/python.sh -B -u /check_isaac.py --viz none --device cuda:0
```

Проверка прошла на RTX 5090. Высота куба изменилась с 0,9995 до 0,9405 м. [Лог проверки](runs/isaac.zWDzt3oT/physx.log)

## Прогоны ходьбы

`run_walk.sh` запускает одного робота на плоской поверхности. Сначала симуляция идёт 2 секунды для выхода на походку, затем скрипт сохраняет 10 секунд при 50 Гц. В логе есть состояния суставов, IMU, команда в системе базы, нормальные силы контакта и эталонная поза виртуальной камеры. Физика работает с шагом 5 мс, запись идёт с шагом контроллера 20 мс. При сбросе робота запись прерывается. Полный лог публикуется после успешного прогона.

Контейнер использует существующий образ и локальные копии USD и весов из каталога ресурсов Isaac Sim 6.1. Скрипт проверяет SHA-256 файлов перед запуском. Код записи и ресурсы подключаются на чтение. На запись доступны отдельный каталог прогона и кэш Warp внутри `SharpStep-sandbox`. Сеть отключена.

```bash
image=isaac-lab-base-humanoids-1000-b55f8890:latest
bash projects/SharpStep-sandbox/run_walk.sh "$image" h1 0.4 42
bash projects/SharpStep-sandbox/run_walk.sh "$image" go2 0.4 42
```

Последние два аргумента задают прямолинейную скорость в м/с и seed. Лог и метаданные лежат в `data/` нового прогона, а `baseline.json` содержит ошибки на 20, 40, 60 и 100 мс. Для независимой проверки и построения графика укажите каталог, который вывел скрипт запуска, и используйте Python с NumPy, SciPy и Matplotlib.

```bash
run_dir=projects/SharpStep-sandbox/runs/h1.0P3NDP56
MPLCONFIGDIR=projects/SharpStep-sandbox/cache/matplotlib \
  python3 -B projects/SharpStep-sandbox/verify_walk.py "$run_dir"
```

H1 прошёл 10 секунд без сброса. Камера сместилась по горизонтали на 4,05 м. Сохранена 501 запись с 19 суставами и нормальными силами контакта обеих ног. [График H1](runs/h1.0P3NDP56/baseline.png) · [Данные H1](runs/h1.0P3NDP56/data/walk.jsonl)

## Пилотное сравнение на Go2

Go2 выбран для проверки процедуры на четвероногом. В наборе пять прямолинейных прогонов по 10 секунд на плоской поверхности. Три прогона со скоростями 0,25, 0,55 и 0,85 м/с использованы при обучении. Два прогона со скоростями 0,40 и 0,70 м/с оставлены целиком для теста. В каждом тестовом прогоне 491 общий момент прогноза на всех горизонтах.

Обе модели используют гребневую регрессию и историю из шести измерений, охватывающую 100 мс. Одна модель получает только IMU, вторая дополнительно получает положения и скорости суставов, нормальные силы контакта и команды. Они прогнозируют смещение и поворот в системе камеры в момент прогноза. Эталонные позы участвуют в формировании целей. Скорость, вычисленная по двум последним эталонным позам, используется отдельно как офлайн-ориентир.

На горизонте 100 мс ошибка положения снизилась с 27,96 до 5,15 мм, а ошибка ориентации с 0,84° до 0,78° при добавлении сигналов. Это результат двух тестовых прогонов на одной поверхности. [График Go2](runs/go2-pilot/comparison.png) · [Разбиение и метрики](runs/go2-pilot/metrics.json) · [Проверка логов](runs/go2-pilot/validation.json)

```bash
runs=projects/SharpStep-sandbox/runs
MPLCONFIGDIR=projects/SharpStep-sandbox/cache/matplotlib \
  python3 -B projects/SharpStep-sandbox/compare_forecasters.py \
  --train "$runs/go2.l1q0cx0n" "$runs/go2.9Jki7hO3" "$runs/go2.Y3d5x2st" \
  --test "$runs/go2.TMJRG1LM" "$runs/go2.vYhKi7oi" --output "$runs/go2-pilot-repeat"
```

## Стенд выбора экспозиции

`run_exposure_recording.sh` записывает Go2 после обновления буферов сцены на каждом шаге PhysX. В каждой непрерывной траектории 2401 измерение за 12 секунд. Показания идут при 200 Гц, команды обновляются при 50 Гц. Прогоны включают прямую ходьбу, разгон и торможение, смену курса и сочетание этих движений. NPZ содержит абсолютную позу камеры, IMU, суставы, команды, нормальные силы контакта и высоты лап. При сбросе среды весь прогон исключается и его номер сохраняется в метаданных.

В основном сравнении использовали опубликованную политику `Isaac-Velocity-Rough-UnitreeGo2` на плоской поверхности. Проверка высот и контактов показала перенос лап. Из 24 обучающих и 16 тестовых попыток остались 21 и 15 непрерывных прогонов соответственно. До этого проверили стенд на 24 + 12 траекториях с политикой `flat`. У неё высота лап менялась лишь на миллиметры, поэтому её результаты служат предварительной проверкой. [Метаданные обучения](runs/exposure-rough-train.mUhmFqRn/data/metadata.json) · [Метаданные теста](runs/exposure-rough-test.PK1am4FQ/data/metadata.json)

Каждые 100 мс алгоритм выбирает один из пяти стартов экспозиции вперёд на 5–45 мс. У всех методов одинаковое число экспозиций длительностью 20 мс. Средняя частота составляет 10 кадров/с, интервалы при адаптивной съёмке составляют 60–140 мс. Две обучаемые модели предсказывают поправку к движению по команде. Одна получает IMU и команду, вторая также получает суставы и контакты. Момент съёмки выбирается по прогнозу и фиксированному профилю глубины. Эталонные тестовые позы используются для измерения смаза и рендера.

Для оценки используем статичную виртуальную комнату с текстурированными поверхностями. На всех 1725 кадрах каждого метода измеряем разброс проекции 63 статичных точек за экспозицию. На каждом десятом кадре сопоставляем синтетическую экспозицию с резким изображением середины экспозиции. Модель со всеми сигналами снизила 95-й процентиль разброса с 0,747 до 0,697 пикселя относительно равномерной съёмки. Средний PSNR на 180 рендерах вырос с 30,15 до 31,12 дБ. Для сравнения с гироскопом и с прогнозом по IMU и команде интервалы бутстрэпа по прогонам включают ноль. [График](runs/exposure-rough-evaluation/blur.png) · [Синтетические кадры](runs/exposure-rough-evaluation/frames.png) · [Метрики](runs/exposure-rough-evaluation/metrics.json)

Скрипт построчного воспроизведения применяет к тем же экспозициям rolling shutter. Строки получают равномерно разнесённые времена старта в пределах 10 мс, между замерами поза интерполируется. Сравнение с резкими строками оценивает смаз, сравнение с резким глобальным кадром включает смаз и геометрическое искажение. Средний PSNR к глобальному эталону на 180 рендерах вырос с 28,61 до 29,46 дБ. Это проверка существующего расписания с построчным считыванием. [Построчный рендер](runs/exposure-rolling-evaluation/frames.png) · [Метрики rolling shutter](runs/exposure-rolling-evaluation/metrics.json)

Для повторной записи прогоны создаются в новых папках. `rough` использует проверенные USD и политику из `assets/go2-rough`.

```bash
stand=projects/SharpStep-sandbox
image=isaac-lab-base-humanoids-1000-b55f8890:latest
bash "$stand/run_exposure_recording.sh" "$image" rough-train 6 521 rough
bash "$stand/run_exposure_recording.sh" "$image" rough-test 4 1049 rough
```

Для оценки используйте Python с NumPy, SciPy и Matplotlib. Ниже повтор оценки на сохранённых прогонах.

```bash
stand=projects/SharpStep-sandbox
runs="$stand/runs"
export MPLCONFIGDIR="$stand/cache/matplotlib" OPENBLAS_NUM_THREADS=1
python3 -B "$stand/evaluate_exposure.py" \
  --train "$runs/exposure-rough-train.mUhmFqRn" --test "$runs/exposure-rough-test.PK1am4FQ" \
  --output "$runs/exposure-rough-repeat"
python3 -B "$stand/replay_rolling_exposure.py" \
  --evaluation "$runs/exposure-rough-repeat" --output "$runs/exposure-rolling-repeat" --readout_ms 10
```

## Подтверждающий эксперимент

[Протокол v1](exposure_novelty_protocol.json) фиксирует профили движения, поверхности, seed, допустимый интервал между кадрами 80–120 мс и метрики. Экспозиция составляет 20 мс при среднем темпе 10 кадров/с. Основное сравнение объединяет плоскую и волнистую поверхности. Случайный рельеф отложен отдельно для проверки переноса.

На обучении сравниваются две цели одной гребневой модели. Первая оценивает поправку к номинальной траектории по команде, вторая предсказывает разброс проекции для пяти возможных стартов экспозиции. Валидация выбирает цель отдельно для полного набора сигналов и для IMU с командой. Вклад суставов и контактов измеряется добавлением каждого блока по отдельности при цели, выбранной для полной модели.

Веса и контрольные суммы [зафиксированы до записи подтверждающих серий](runs/novelty-frozen-v1/frozen.json). Валидация выбрала прогноз позы для обоих основных вариантов. Для полной модели 95-й процентиль смаза на валидации составил 0,774 пикселя при прогнозе позы и 0,795 при прямом прогнозе смаза. Эти числа использованы для выбора модели. Итоговый тест оценивает зафиксированный вариант.

```bash
stand=projects/SharpStep-sandbox
runs="$stand/runs"
export MPLCONFIGDIR="$stand/cache/matplotlib" OPENBLAS_NUM_THREADS=1
python3 -B "$stand/exposure_novelty.py" develop \
  --train "$runs/exposure-novelty-train-flat.H3R1ifys" "$runs/exposure-novelty-train-wave.IfcVsTeh" \
  --validation "$runs/exposure-novelty-validation-flat.A1r0mtat" "$runs/exposure-novelty-validation-wave.XCC0gD1d" \
  --output "$runs/novelty-frozen-repeat"
python3 -B "$stand/exposure_novelty.py" confirm --frozen "$runs/novelty-frozen-repeat" \
  --test "$runs/exposure-novelty-confirm-flat.I5xGZ48n" "$runs/exposure-novelty-confirm-wave.HRYYaiw5" \
         "$runs/exposure-novelty-confirm-uneven.xaR7XOgB" --output "$runs/novelty-confirmation-repeat"
python3 -B "$stand/report_exposure_novelty.py" "$runs/novelty-confirmation-repeat"
```

На основном тесте сохранилось 62 из 64 прогонов. Полный набор снизил p95 смаза с 0,714 до 0,688 пикселя относительно прогноза по IMU и команде. Относительное снижение составило **3,7%** при парном бутстрэп-интервале **от 1,0% до 7,6%**. Оценка ниже заранее выбранного инженерного ориентира 5%. По сравнению с гироскопом и командой снижение составило **6,0%** с интервалом от 2,4% до 10,9%. На отложенном случайном рельефе точечная оценка относительно IMU с командой составила 4,5% на 24 прогонах. На 744 синтетических кадрах для каждого метода PSNR вырос с 31,42 до 31,65 дБ относительно IMU с командой. [График](runs/novelty-confirmation-v1/confirmation.png) · [Подтверждающие метрики](runs/novelty-confirmation-v1/metrics.json) · [Данные по кадрам](runs/novelty-confirmation-v1/frames.csv) · [Проверка изображений и интервалов](runs/novelty-confirmation-v1/image_checks.json)

Дополнительный анализ указывает на вклад суставов. Их добавление снизило p95 на 2,7% с интервалом от 0,5% до 6,3%. Добавление контактов к суставам дало оценку около 1,0% с интервалом от −0,4% до 3,3%. В окрестностях смены команды оценка для всех сигналов составила 7,5%, но интервал включает ноль. Эти интервалы относятся к исследовательскому анализу без поправки на число сравнений. [Раздельный анализ](runs/novelty-confirmation-v1/exploratory_intervals.json)

```bash
python3 -B projects/SharpStep-sandbox/analyze_exposure_ablations.py \
  projects/SharpStep-sandbox/runs/novelty-confirmation-v1/frames.csv
```

Работы о гироскопическом триггере и восстановлении кадров по колебаниям походки дают близкие точки сравнения. Этот протокол проверяет добавочную пользу суставов и контактов для решения **до экспозиции** при фиксированном кадровом бюджете. [Гироскопический триггер Mutlu et al.](https://open.metu.edu.tr/handle/11511/30501) · [Восстановление кадров Gultekin et al.](https://doi.org/10.1049/iet-ipr.2018.6678)

### Потоковый планировщик экспозиции

`stream_exposure.py` принимает события телеметрии в JSONL и выдаёт запрошенное время экспозиции. Входы модели включают только измерения, полученные к назначенному моменту решения. Запуск проверяет хеши зафиксированных весов, кода и метаданных Go2. Каналы и их порядок берутся из этих метаданных. Входной поток использует одну синхронизированную шкалу времени. Цикл принимает решения через каждые 100 мс и выбирает разрешённое смещение с учётом минимального времени до экспозиции.

Строка телеметрии содержит `time_s`, `imu` (три скорости вращения в рад/с, затем три компоненты собственной акселерации в м/с²) и `command` (две скорости в м/с и скорость рыскания в рад/с). Для полной модели нужны `joints` (положения в рад, затем скорости в рад/с) и `contacts_n` (модули нормальной силы в ньютонах). Строка `{"decision_s":0.5}` запрашивает одно решение, когда буфер уже содержит историю за последние 100 мс. При ошибке времени или устаревших данных скрипт завершает обработку с диагностикой. Выход `requested_exposure_start_s` предназначен для адаптера камеры. Время фактической экспозиции измеряется отдельно на камере.

```bash
stand=projects/SharpStep-sandbox
runs="$stand/runs"
metadata="$runs/exposure-novelty-train-flat.H3R1ifys/data/metadata.json"
export MPLCONFIGDIR="$stand/cache/matplotlib" OPENBLAS_NUM_THREADS=1
python3 -B "$stand/stream_exposure.py" --frozen "$runs/novelty-frozen-v1" \
  --metadata "$metadata" --method full < telemetry_events.jsonl > requested_exposures.jsonl
python3 -B "$stand/verify_exposure_stream.py" "$runs/novelty-confirmation-v1" \
  "$metadata" "$runs/stream-verification-repeat"
```

Повтор по телеметрии воспроизвёл 39 560 решений в четырёх режимах. Для полной модели p95 времени расчёта на лабораторном CPU составил 0,183 мс при заранее заполненном буфере. Эта величина измеряет обработку решения, а задержка между датчиком и камерой пока не измерена. [Отчёт потоковой проверки](runs/stream-verification-v1/stream_verification.json)

### Проверка времени камеры

`measure_capture_timing.py` принимает измеренные события фактического триггера и начала экспозиции. Все времена берутся с одной синхронизированной шкалы. `trigger_s` — время фактически поданного триггера, `exposure_start_s` и `exposure_ms` — измеренное начало и длительность. Для пропущенного кадра оба поля экспозиции должны быть `null`. Скрипт считает пропуски, задержку триггера, ошибку фактического старта относительно запроса и интервалы между кадрами.

```json
{"run":"walk-01","requested_exposure_start_s":0.125,"trigger_s":0.121,"exposure_start_s":0.126,"exposure_ms":20.0}
```

```bash
python3 -B projects/SharpStep-sandbox/measure_capture_timing.py capture_timing.jsonl > capture_timing_summary.json
```

### Метрика зрения для физической проверки

`score_capture_tracks.py` оценивает долю признаков, которые удаётся отследить между соседними кадрами, и отдельно сохраняет фактические интервалы между экспозициями. Используется оптический поток Lucas–Kanade с проверкой ошибки при проходе вперёд и назад. Требуются OpenCV и NumPy. Скрипт проверен на синтетическом сдвиге кадров.

По строке JSONL на кадр, в порядке времени для каждого прогона. `exposure_start_s` берётся из измеренного времени экспозиции. `image` может быть относительным путём от файла JSONL.

```json
{"run":"walk-01","method":"periodic","exposure_start_s":0.100,"image":"frames/walk-01/0001.png"}
```

```bash
python3 -B projects/SharpStep-sandbox/score_capture_tracks.py capture.jsonl track_scores.json
```

### Сравнение кадров по парным прогонам

Перед записью закрепите число кадров, длительность экспозиции, средний FPS, пределы интервалов и состав блоков. Каждый блок представляет повтор одного маршрута со всеми четырьмя режимами. Порядок режимов в блоке следует определить заранее. Допуски в плане задаются по измерениям синхронизации и задержки конкретной камеры. Числа ниже показывают формат для одного блока.

```json
{
  "settings": {
    "frames_per_run": 120,
    "exposure_ms": 20,
    "exposure_tolerance_ms": 0.1,
    "interval_ms": [80, 120],
    "timestamp_tolerance_ms": 0.1,
    "mean_fps": 10,
    "fps_tolerance": 0.05,
    "max_start_error_ms": 1
  },
  "matches": [
    {
      "block": "flat-straight-repeat-01",
      "runs": {
        "periodic": "p01",
        "gyro_command": "g01",
        "imu_command": "i01",
        "full": "f01"
      }
    }
  ]
}
```

```bash
python3 -B projects/SharpStep-sandbox/compare_physical_captures.py \
  capture_plan.json capture_timing.jsonl capture.jsonl > capture_comparison.json
```

Анализ сверяет время кадров с журналом экспозиции и проверяет фактические условия съёмки. Если есть пропуск или нарушен допуск, отчёт показывает причину и оставляет оценку эффекта пустой. При соблюдении протокола он считает разницу в доле отслеженных признаков в процентных пунктах. Бутстрэп повторно выбирает целые блоки маршрутов. При одном блоке выводится только точечная разница. На синтетической проверке восемь согласованных прогонов дали нулевые разницы, а пропущенный кадр и несовпадение времён были обнаружены.

### Контролируемый тест на шести режимах

Для итогового теста добавлены раздельные режимы `joints` и `contacts`. План содержит полный набор из шести режимов в каждом повторе маршрута. Их порядок уравновешен внутри каждой комбинации поверхности и профиля движения. Хеши модели, кода и описания датчиков связывают план с планировщиком и анализатором. Состав маршрутов, допуски и число повторов фиксируются по пилотным измерениям до записи теста. Основная метрика — разница долей отслеженных признаков между полным набором и IMU с командой. Она оценивает качество для машинного зрения. [Протокол](physical_capture_protocol.json)

Ожидается фиксированная выдержка 20 мс, отключённые автоэкспозиция и автоусиление, лог измеренного начала и длительности экспозиции, а также телеметрия и триггер на общей шкале времени. `time_s` задаёт момент измерения. `available_s` задаёт момент поступления всего пакета на вычислитель. Планировщик учитывает оба времени и выдаёт один запрос на 100 мс. Первый и последний запрос используют смещение 25 мс. Запас по интервалам рассчитывается из допустимой ошибки старта и синхронизации.

Пример ниже показывает формат команды на допусках синтетического прогона. Для реальной камеры значения определяются пилотными измерениями. Формат телеметрии требует положения и скорости суставов в порядке из замороженных метаданных и нормальные силы лап в ньютонах для соответствующих режимов. Сырые коды датчика перед использованием нужно откалибровать.

```bash
set -e
stand=projects/SharpStep-sandbox
runs="$stand/runs"
metadata="$runs/exposure-novelty-train-flat.H3R1ifys/data/metadata.json"
export MPLCONFIGDIR="$stand/cache/matplotlib" OPENBLAS_NUM_THREADS=1
python3 -B "$stand/physical_capture_plan.py" "$runs/novelty-frozen-v1" "$metadata" capture_plan_v2.json \
  --exposure-tolerance-ms 0.1 --timestamp-tolerance-ms 0.1 --max-start-error-ms 1 \
  --min-lead-ms 5 --max-sample-age-ms 6
python3 -B "$stand/stream_exposure.py" --frozen "$runs/novelty-frozen-v1" --metadata "$metadata" \
  --capture-plan capture_plan_v2.json --run-id B001-R1 < telemetry_events.jsonl > exposure_requests.jsonl
python3 -B "$stand/compare_physical_captures.py" capture_plan_v2.json capture_timing.jsonl capture.jsonl \
  --timing-only > capture_preflight.json
python3 -B "$stand/compare_physical_captures.py" capture_plan_v2.json capture_timing.jsonl capture.jsonl \
  > capture_comparison.json
```

Журнал камеры сохраняет поля `run`, `method`, `decision_s` и `requested_exposure_start_s` из запроса. `trigger_s`, `exposure_start_s` и `exposure_ms` берутся из измерений на камере. Проверка `--timing-only` использует метки и манифест кадров до чтения пикселей. Полный анализ читает изображения, если выдержка, порядок режимов, бюджет и интервалы соблюдены. Камерный адаптер связывает запросы с измерениями конкретного устройства.

### Импорт аппаратных меток для пилота

Для пилота выделите один блок из созданного плана. Импортёр принимает JSONL с запросами планировщика, фронтами аппаратного триггера и экспозиции и индексом записанных кадров. Строки аппаратного журнала содержат `run`, `slot` с нуля, `edge` (`trigger_rise`, `exposure_rise` или `exposure_fall`) и `clock_ns` в целых наносекундах аппаратных часов. Для `exposure_fall` добавляется `frame_id` камеры. В индексе кадра нужны `run`, `frame_id` и `image` с путём относительно файла индекса. Выдержка считается по двум фронтам. Кадр сопоставляется с экспозицией по идентификатору. Адаптер выбранной камеры должен передать эту аппаратную связь.

При записи на общих часах используйте `--shared-clock`. Для отдельных аппаратных часов используйте `--sync sync.jsonl`. В каждой строке синхронизации нужны `clock_ns`, `session_s`, `reference_error_ms` и `role` со значением `fit` или `verify`. Проверочные импульсы лежат внутри интервала подгонки и задаются отдельно. Запросы с потерянными слотами распознаются по сетке времени. Если регистратор ставит `slot` в сам журнал запросов, сохраняется и информация о потере первого запроса.

```bash
python3 -B "$stand/import_camera_trace.py" pilot-plan capture_plan_v2.json B001 pilot_plan.json
python3 -B "$stand/import_camera_trace.py" import pilot_plan.json exposure_requests.jsonl \
  camera_edges.jsonl image_index.jsonl pilot_import --sync sync.jsonl
python3 -B "$stand/compare_physical_captures.py" pilot_plan.json pilot_import/timing.jsonl \
  pilot_import/images.jsonl > pilot_comparison.json
```

Импортёр пишет `import_audit.json` с количеством запросов, фронтов, сопоставленных кадров и контрольными суммами. При подходящих метках он также запускает проверку бюджета и выдержки без чтения пикселей. Сквозной тест с отдельными синтетическими часами проверил 96 кадров, пропуск кадра, слишком короткую выдержку и ошибку проверочного импульса. [Результат проверки](runs/camera-trace-dryrun-v1/verification.json)

#### Verify capture requests against recorded telemetry

Save the scheduler's raw input stream for each run as `telemetry/<run-id>.jsonl`. Keep the decision events and both the sampling and availability timestamps. After importing the camera logs, replay each stream through the frozen scheduler and check that it reproduces the request log and that the camera timing log refers to the same requests.

```bash
python3 -B "$stand/verify_capture_replay.py" pilot_plan.json "$runs/novelty-frozen-v1" "$metadata" \
  telemetry exposure_requests.jsonl pilot_import/timing.jsonl pilot_replay_audit.json
```

The audit records hashes of the inputs, counts by method, and mismatches by slot. It checks whether the scheduler's output follows from the recorded inputs. The camera preflight checks clock alignment, exposure duration, and frame delivery separately. The archived synthetic block reproduced all 96 requests across six methods. The replay also caught an altered request that still passed the cadence checks, and rejected stale telemetry. [Replay test summary](runs/capture-replay-audit-v1/verification.json)

В прогоне с архивной телеметрией и синтетической камерой проверены 36 запусков и 576 кадров. Событие, пришедшее после момента решения, не попало в признаки. Пропуск кадра и смещение запроса вне допустимой сетки дали диагностический отчёт до чтения пикселей. [Проверка](runs/controlled-capture-dryrun-v1/verification.json) · [Пример сформированного плана](runs/controlled-capture-dryrun-v1/plan.json)

Потоковый планировщик в обычном режиме точно воспроизвёл 59 340 архивных решений по всем шести методам. Для полной модели p95 времени расчёта составил 0,189 мс при заполненном буфере. [Отчёт](runs/controlled-stream-verification-v1/stream_verification.json)

На уже открытых симуляционных траекториях оценили чувствительность к запасу на ошибку времени 2,2 мс и задержке пакетов 1 мс. При 200 Гц такая задержка оставляет последнее доступное измерение возрастом 5 мс. На плоскости и волнах снижение p95 при использовании всех сигналов относительно IMU с командой составило 2,54%, парный 95% интервал 1,24–5,36%. При тех же настройках на неровном рельефе оценка составила 2,35% с интервалом от −2,01% до 5,71%. Это инженерный повтор без переобучения с модельной задержкой. Задержка реальной камеры и транспорта остаётся предметом пилотного измерения. [Метрики чувствительности](runs/controlled-capture-dryrun-v1/timing_sensitivity.json)

```bash
python3 -B "$stand/verify_physical_capture.py" "$runs/novelty-frozen-v1" "$metadata" \
  "$runs/exposure-novelty-confirm-flat.I5xGZ48n/data/trajectories.npz" "$runs/controlled-capture-dryrun-repeat"
python3 -B "$stand/verify_exposure_stream.py" "$runs/novelty-confirmation-v1" "$metadata" \
  "$runs/stream-all-methods-repeat" --include-ablations
python3 -B "$stand/analyze_capture_constraints.py" "$runs/adaptive-confirmation-v1/metrics.json" \
  "$runs/controlled-capture-dryrun-repeat/timing_sensitivity.json"
```

## Прогноз реального движения Go2 на JEPLO

Независимая офлайн-проверка использует записи IMU, углы и скорости 12 суставов, сырые показания датчиков четырёх лап и эталонную траекторию mocap. На вход каждого прогноза попадают лишь уже доступные измерения. Из позы LiDAR по опубликованной геометрии рассчитывается эталонное движение виртуальной точки крепления камеры. Модели обучены на `EIL_Box` и `EIL_Mask1`. Разбиение, окна телеметрии и основную метрику зафиксировали перед расчётом на `EIL_Mask2` и `EIL_Stairs`. [Источник JEPLO](https://huggingface.co/datasets/ASIG-Lab/JEPLO-Dataset) · [Протокол](real_motion_protocol.json)

Угловая RMSE на горизонте 100 мс в градусах. Меньше означает точнее.

| Отложенный прогон | IMU | IMU + суставы | IMU + датчики лап | Все сигналы |
| --- | ---: | ---: | ---: | ---: |
| EIL_Mask2 | 3,318 | 3,261 | 3,284 | 3,244 |
| EIL_Stairs | 3,440 | 3,606 | 3,469 | 3,609 |

Добавление суставов снизило угловую ошибку на 1,7% на первом маршруте и повысило её на 4,8% на втором. Показания лап без суставов дали изменение −1,0% и +0,8% соответственно. Два отложенных маршрута дают описательное сравнение. Выделить вклад лестницы отдельно от остальных различий между маршрутами по этим данным нельзя. В четырёх выбранных записях отсутствуют команды скорости и RGB-кадры. Результат относится к прогнозу измеренного движения виртуального крепления и не даёт оценки смаза или эффекта выбора экспозиции на реальных кадрах. [График](runs/jeplo-motion-v1/real_motion.png) · [Метрики и хеши исходных данных](runs/jeplo-motion-v1/metrics.json)

Из корня `humanoid_ws` загрузите четыре записи по зафиксированной ревизии. Для повторного прогона укажите новый каталог результатов. Требуются Python 3.11 или новее, NumPy, SciPy, Matplotlib и rosbags.

```bash
set -e
stand=projects/SharpStep-sandbox
data="$stand/cache/jeplo"
revision=3bc26fd218df48e830af916983a108792bcea45c
repo="https://huggingface.co/datasets/ASIG-Lab/JEPLO-Dataset/resolve/$revision"
mkdir -p "$data/msg"

fetch() {
  if test ! -f "$2"; then
    curl -fsSL -C - --connect-timeout 10 --max-time 600 -o "$2.part" "$repo/$1"
    mv -T "$2.part" "$2"
  fi
}

fetch LICENSE "$data/LICENSE"
for name in BmsState IMUState LowStateStamped MotorState; do
  fetch "unitree_msgs/msg/$name.msg" "$data/msg/$name.msg"
done
for run in EIL_Box EIL_Mask1 EIL_Mask2 EIL_Stairs; do
  mkdir -p "$data/$run"
  fetch "gt/$run.txt" "$data/$run/gt.txt"
  fetch "bags/$run/${run}_0.db3" "$data/$run/rosbag.db3"
done

python3 -m venv "$stand/cache/jeplo-repro-env"
python="$stand/cache/jeplo-repro-env/bin/python"
"$python" -m pip install numpy==1.26.0 scipy==1.15.3 matplotlib==3.10.3 rosbags==0.11.0
MPLCONFIGDIR="$stand/cache/matplotlib" OPENBLAS_NUM_THREADS=1 "$python" -B \
  "$stand/evaluate_real_motion.py" --data "$data" --output "$stand/runs/jeplo-motion-repeat"
```

## Выбор группы сигналов в момент решения

В этом эксперименте исходные прогнозы зафиксированы. На новых записях обучается только модель, которая решает, стоит ли заменить рекомендацию IMU с командой рекомендацией по суставам, по датчикам лап или по обоим источникам. Целевая величина для обучения равна ожидаемой разнице превышений порога p95. Во время съёмки модель видит историю телеметрии и расхождение прогнозов. Она использует базовую рекомендацию, если ожидаемый выигрыш остальных вариантов неположителен.

Калибровочные прогоны и подтверждающие прогоны используют разные seed. В каждом эпизоде все режимы начинают и заканчивают съёмку с одним смещением. Это даёт в точности одинаковую среднюю частоту 10 кадров/с при выдержке 20 мс и интервалах 80–120 мс. Парный бутстрэп повторно выбирает целые партии, созданные с одним seed, внутри каждой поверхности. [Протокол](adaptive_exposure_protocol.json)

В калибровке сохранились 66 из 72 прогонов. В независимом тесте сохранился 91 из 96 прогонов на плоскости и волнах и 31 из 32 на неровном рельефе. Каждый из девяти режимов выбрал 14 030 кадров.

| Сравнение на плоскости и волнах | Снижение p95 смаза | Парный 95% интервал |
| --- | ---: | ---: |
| Все сигналы против IMU с командой | 2,68% | 1,44% … 5,07% |
| Адаптивный выбор против IMU с командой | 1,76% | 0,76% … 3,89% |
| Адаптивный выбор против всех сигналов | −0,95% | −1,78% … −0,08% |
| Только добавление суставов к IMU с командой | 2,13% | 1,06% … 4,49% |
| Только добавление сигналов лап к IMU с командой | 1,73% | 0,94% … 3,68% |

Переключение уступило постоянному использованию всех сигналов. На неровном рельефе оценки относительно IMU с командой составили +4,11% для всех сигналов и +3,95% для переключения, оба интервала включают ноль. В разрезе движений постоянный полный набор дал наибольшую оценку на прямой ходьбе с постоянной командой, +10,74% при интервале 2,62–14,56%. На поворотах оценка составила +0,98% при интервале −0,91–2,81%. Это описательные результаты по профилям. В дополнительном сравнении включение датчиков лап сверх суставов дало +0,57%, интервал от −0,21% до 1,10%. [График](runs/adaptive-confirmation-v1/adaptive_exposure.png) · [Метрики](runs/adaptive-confirmation-v1/metrics.json) · [Данные по кадрам](runs/adaptive-confirmation-v1/frames.csv) · [Раздельный анализ](runs/adaptive-confirmation-v1/sensor_contrasts.json)

```bash
set -e
stand=projects/SharpStep-sandbox
runs="$stand/runs"
image=isaac-lab-base-humanoids-1000-b55f8890:latest
export MPLCONFIGDIR="$stand/cache/matplotlib" OPENBLAS_NUM_THREADS=1
python3 -B "$stand/record_adaptive_split.py" "$image" calibration "$runs/adaptive-calibration-repeat.json"
python3 -B "$stand/adaptive_exposure.py" calibrate \
  "$runs/adaptive-calibration-repeat.json" "$runs/adaptive-frozen-repeat"
python3 -B "$stand/record_adaptive_split.py" "$image" confirmation "$runs/adaptive-confirmation-repeat.json" \
  --frozen "$runs/adaptive-frozen-repeat"
python3 -B "$stand/adaptive_exposure.py" confirm \
  "$runs/adaptive-confirmation-repeat.json" "$runs/adaptive-results-repeat" --frozen "$runs/adaptive-frozen-repeat"
python3 -B "$stand/analyze_adaptive_sensor_ablation.py" \
  "$runs/adaptive-results-repeat/frames.csv" "$runs/adaptive-results-repeat/sensor_contrasts.json"
```

Чтобы пересчитать метрики на сохранённых траекториях, используйте `runs/adaptive-confirmation-index.json` и модель `runs/adaptive-frozen-v1`. Каждая партия IsaacLab записывается в свой каталог. Для повторной записи используйте новые пути индексов.

## Офлайн-выбор реальных кадров Go2-W из OctoSense

OctoSense содержит две записи Go2-W со стереовидео 100 Гц, IMU камеры 400 Гц, энкодерами, показаниями лап и джойстиком. Входы моделей берутся из записей до решения. Модели обучаются предсказывать число геометрически согласованных стереосовпадений среди пяти ближайших моментов съёмки. На второй записи сравниваем эти совпадения и отслеживание признаков Lucas–Kanade на шести заранее заданных отрезках. Отбор даёт по одному кадру примерно каждые 100 мс, сравниваемые методы используют общие первый и последний кадры. При пропусках джойстика маска доступности передаётся всем моделям. Для калибровки использовали четыре 24-секундных отрезка первой записи. [Источник OctoSense](https://huggingface.co/datasets/anthonytec2/OctoSense) · [Протокол](octosense_replay_protocol.json)

На второй записи каждый режим выбрал 1440 пар кадров. Фактические интервалы составили 89,74–110,26 мс. По сравнению с IMU и джойстиком добавление суставов и показаний лап снизило среднее число стереосовпадений с 77,53 до 76,78 на кадр. Разница по шести отрезкам составила от −1,15 до −0,25 совпадения. Доля отслеженных признаков изменилась с 93,91% до 93,95%, на 0,04 процентного пункта. Оценка описывает одну отложенную запись колёсного Go2-W. [График](runs/octosense-confirmation-v1/octosense_replay.png) · [Метрики](runs/octosense-confirmation-v1/metrics.json) · [Индексы кадров](runs/octosense-confirmation-v1/frames.csv)

Исходные HDF5 и MP4 задаются по ревизии и контрольным суммам в протоколе. Загрузчик может читать нужные каналы короткими диапазонами по HTTP. Он также поддерживает полный локальный `data.h5` и проверяет его SHA-256. Декодирование требует FFmpeg с HEVC, подсчёт признаков использует OpenCV 4.11. Для использованного Python-окружения версии основных пакетов были NumPy 1.26.0, SciPy 1.15.3, Matplotlib 3.10.3, h5py 3.16.0, hdf5plugin 7.1.0, fsspec 2024.6.1 и aiohttp 3.11.11.

```bash
set -e
stand=projects/SharpStep-sandbox
data="$stand/cache/octosense-repeat"
runs="$stand/runs"
export MPLCONFIGDIR="$stand/cache/matplotlib" OPENBLAS_NUM_THREADS=1
source=https://huggingface.co/datasets/anthonytec2/OctoSense/resolve/ba8cd6d897b199104999b1be1ff0dce50ee262e2/unitree/sess1
mkdir -p "$data/short" "$data/long"
for side in left right; do
  curl -fsSL -C - -o "$data/short/img_$side.mp4" "$source/rosbag2_2026_02_03-16_01_52/img_$side.mp4"
  curl -fsSL -C - -o "$data/long/img_$side.mp4" "$source/rosbag2_2026_02_03-16_05_44/img_$side.mp4"
done
python3 -B "$stand/octosense_read.py" calibration "$data/short" "$data/calibration-channels"
python3 -B "$stand/octosense_read.py" holdout "$data/long" "$data/holdout-channels"
python3 -B "$stand/octosense_replay.py" calibrate \
  "$data/calibration-channels" "$data/short" "$runs/octosense-frozen-repeat"
python3 -B "$stand/octosense_replay.py" confirm \
  "$data/holdout-channels" "$data/long" "$runs/octosense-results-repeat" --frozen "$runs/octosense-frozen-repeat"
python3 -B "$stand/report_octosense_replay.py" "$runs/octosense-results-repeat"
```

RGB-запись даёт измеренное время съёмки, пары кадров и наблюдаемое качество машинного зрения. В опубликованном HDF5 нет значений выдержки и усиления. Авторы публикуют конфигурацию контроллера, который может менять выдержку и усиление. Для оценки эффекта запуска камеры с фиксированными 20 мс и задержки физического триггера нужна отдельная запись с измеренным временем начала и длительностью экспозиции. [Исходный конфиг камер OctoSense](https://github.com/anthonytec2/OctoSense/blob/b90309077dba98a4e706cfc4b2a66eb73ddd2803/OctoSense/data_collect/launch/system.launch.py#L65-L88)

## Сравнение с реактивным триггером по балансу опоры

ROS Biped Synchronizer для HRP5P уже использует малую разность вертикальных нагрузок на ноги как условие съёмки. Для Go2 сравниваются суммы нагрузок по диагональным парам или по сторонам корпуса. Группировку и порог выбирают на исходной валидации. Вторая реактивная база проверяет модуль угловой скорости непосредственно перед очередным доступным моментом старта. [Реализация AIST](https://github.com/isri-aist/ros_biped_synchronizer/blob/e938ec82c83f119259864f05455eef5ec8ba156f/src/ros_biped_synchronizer.cpp#L105-L144) · [Протокол сравнения](force_trigger_protocol.json)

Реактивные правила читают датчик за 5 мс до каждого возможного старта. Они выбирают первый допустимый момент, который проходит порог. Если ни один порог не проходит, для сохранения кадрового бюджета используется последний допустимый момент. Первый и последний кадры используют смещение 25 мс. У всех режимов выдержка 20 мс, средний FPS ровно 10 и интервалы 90–110 мс. Обучаемые модели принимают одно решение в начале слота и сохраняют прежние веса. Значения порогов, входы валидации и код фиксируются до записи новых тестовых прогонов.

В тесте сохранились 112 из 120 прогонов, включая 90 на плоскости и волнах и 22 на неровном рельефе. Каждый режим выбрал 12 880 кадров. На основном тесте полный прогноз снизил p95 с 0,731 до 0,704 пикселя относительно правила баланса опоры. Оценка **3,70%** имеет парный 95% интервал **от −0,04% до 5,15%**. Порог по балансу сработал в 7,8% внутренних слотов. В остальных слотах режим использовал последний допустимый старт. Относительно реактивного гироскопа выигрыш составил **0,60%** с интервалом от −2,14% до 2,35%. Относительно обучаемого IMU с командой оценка составила 1,23%, интервал от −1,29% до 3,94%.

На дополнительном тесте неровного рельефа оценка относительно баланса опоры составила 5,03% с интервалом 3,17–8,56% по трём партиям. Заранее закреплённое дополнительное сравнение на плоскости и волнах проверило гипотезу о большей пользе суставов при прямой ходьбе по сравнению с профилем поворота. Разница улучшений составила −1,75 процентного пункта с интервалом от −12,07 до 3,40. Такая выборка оставляет связь эффекта с профилем движения неопределённой. [Метрики](runs/force-trigger-confirmation-v1/metrics.json) · [График](runs/force-trigger-confirmation-v1/force_trigger.png) · [Разрез по профилям](runs/force-trigger-confirmation-v1/profile_interaction.json) · [Кадры](runs/force-trigger-confirmation-v1/frames.csv)

```bash
set -e
stand=projects/SharpStep-sandbox
runs="$stand/runs"
image=isaac-lab-base-humanoids-1000-b55f8890:latest
export MPLCONFIGDIR="$stand/cache/matplotlib" OPENBLAS_NUM_THREADS=1
python3 -B "$stand/force_trigger_benchmark.py" calibrate "$runs/force-trigger-frozen-repeat.json" \
  "$runs/exposure-novelty-validation-flat.A1r0mtat" "$runs/exposure-novelty-validation-wave.XCC0gD1d"
python3 -B "$stand/analyze_force_trigger_profiles.py" freeze \
  "$runs/force-trigger-profile-lock-repeat.json" "$runs/force-trigger-frozen-repeat.json"
python3 -B "$stand/force_trigger_benchmark.py" record "$image" \
  "$runs/force-trigger-frozen-repeat.json" "$runs/force-trigger-index-repeat.json"
python3 -B "$stand/force_trigger_benchmark.py" confirm "$runs/force-trigger-results-repeat" \
  "$runs/force-trigger-frozen-repeat.json" "$runs/force-trigger-index-repeat.json"
python3 -B "$stand/analyze_force_trigger_profiles.py" analyze "$runs/force-trigger-profile-lock-repeat.json" \
  "$runs/force-trigger-results-repeat/frames.csv" "$runs/force-trigger-results-repeat/profile_interaction.json"
```

Для пересчёта исходного теста используйте сохранённые `runs/force-trigger-frozen-v1.json` и `runs/force-trigger-index-v1.json`. Скрипт проверяет, что запись каждой партии началась после фиксации калибровки.

## Открытые записи для проверки выдержки

| Источник | Измерения и ограничение для протокола SharpStep |
| --- | --- |
| [OctoSense](https://huggingface.co/datasets/anthonytec2/OctoSense/blob/ba8cd6d897b199104999b1be1ff0dce50ee262e2/README.md) | Стереокадры 100 Гц и синхронная телеметрия Go2-W. Публичная выгрузка содержит время кадра. Длительность экспозиции и усиление по кадрам отсутствуют, а исходные ROS 2 bags обозначены как неопубликованные. |
| [CEAR](https://daroslab.github.io/cear/Downloads/) | Публикует RGB-изображения и метки, энкодеры и IMU Mini Cheetah. RGB захватывался на 60 Гц с автоэкспозицией. В опубликованной структуре нет выдержки по кадрам и записей нагрузок лап. [Описание захвата](https://arxiv.org/html/2404.04698v1#S3.SS1) |
| [OCELOT](https://arxiv.org/html/2605.21863v1#S4.SS2) | Go2, IMU, суставы и нагрузки лап, RGB на 30 Гц. На равномерной сетке 30 Гц единственный шаг, попадающий в 80–120 мс, равен трём кадрам. При общей начальной фазе варианты момента съёмки в таком архиве совпадут. |
| [TU Delft Go1/DAVIS](https://github.com/SuperJappie08/BEP-Unitree-Event#data-set) | Авторы описывают отдельный ROS-топик выдержки DAVIS и телеметрию Go1. При проверке опубликованная ссылка на папку возвращала HTTP 404. [Отчёт о наборе](https://dielof.nl/assets/pdf/BEP_Report.pdf) |

Для контролируемого теста пригоден архив повторов с разными режимами запуска камеры, измеренными началом и длительностью экспозиции и синхронной телеметрией. Пять рассматриваемых стартов расположены через 10 мс. Их 20-миллисекундные окна перекрываются, поэтому при съёмке одной обычной камерой с глобальным затвором эти варианты проверяют в разных повторах. Стереозапись OctoSense используется для дополнительного анализа наблюдаемых кадров.

## Угловое движение Go2-W в отложенных окнах 20 мс

Дополнительный эксперимент использует измерения VectorNav на сенсорной платформе OctoSense при 400 Гц. По ним интегрируется поворот за каждое возможное 20-миллисекундное окно и измеряется угловой RMS вокруг среднего положения. Для обучения используется короткая запись. Из длинной записи до анализа исключены шесть отрезков ранее проверенного RGB-теста с запасом по времени. Сохранились 48 отрезков по 12 секунд и 5 760 окон на каждый режим. Частота отбора ровно 10 кадров/с, интервалы 90–110 мс. Время начала и длительность этих окон заданы расчётом, а действительная выдержка RGB-камеры остаётся неизвестной. Мера отражает поворот по гироскопу без учёта переноса камеры и глубины сцены. [Источник OctoSense](https://huggingface.co/datasets/anthonytec2/OctoSense) · [Протокол](octosense_angular_protocol.json)

Относительно IMU с джойстиком полный набор сигналов снизил p95 углового разброса с **0,347° до 0,344°**. Оценка составила **0,68%**, парный 95% интервал от −2,99% до 3,76%. Суставы отдельно дали −0,54%, датчики лап отдельно +0,47%. Оба интервала включили ноль. В интервалах повторно выбирались 60-секундные отрезки одной записи. Движение суставов превышало порог, выбранный на обучении, только в 340 из 5 760 окон. Оценки по таким окнам описательные. [Метрики](runs/octosense-angular-test-v1/metrics.json) · [График](runs/octosense-angular-test-v1/angular_spread.png) · [Выбранные окна](runs/octosense-angular-test-v1/frames.csv)

Дополнительный расчёт с доступом к будущим измерениям находит минимально достижимый p95 на той же сетке и при тех же ограничениях интервалов. По эмпирическому порядковому процентилю минимум составил **0,322°**, на **7,15%** ниже результата IMU с джойстиком. Это граница для данной записи и данной меры, вычисленная с полной траекторией. Допустимое расписание, достигающее её, сохранено отдельно. [Граница](runs/octosense-angular-hindsight-v1/bounds.json) · [Расписание](runs/octosense-angular-hindsight-v1/witness.csv)

```bash
set -e
stand=projects/SharpStep-sandbox
runs="$stand/runs"
data="$stand/cache/octosense"
export MPLCONFIGDIR="$stand/cache/matplotlib" OPENBLAS_NUM_THREADS=1
python3 -B "$stand/octosense_angular.py" calibrate "$data/calibration-channels" "$runs/octosense-angular-frozen-repeat"
python3 -B "$stand/octosense_angular.py" confirm "$data/holdout-channels" "$runs/octosense-angular-test-repeat" \
  --frozen "$runs/octosense-angular-frozen-repeat"
python3 -B "$stand/analyze_angular_hindsight.py" "$data/holdout-channels" "$runs/octosense-angular-test-repeat/frames.csv" \
  "$runs/octosense-angular-hindsight-repeat"
```

## When extra sensors change the exposure decision

This retrospective analysis reuses 112 archived Go2 runs from the force-trigger benchmark. It reproduces the archived decisions and blur for all four frozen models using IMU and command, joints, foot contacts, or both additions. It then evaluates each sensor addition twice. For the first comparison, both models start each decision at the same previous offset, taken from the reference schedule. For the second, each model follows its own sequence of offsets. The first comparison isolates a single decision under shared cadence constraints. The second measures the outcome of running each scheduler. Both comparisons use the simulated p95 image-plane RMS spread at 20 ms exposure and 10 frames per second. The independent schedules keep every interval within 90–110 ms.

On flat and wave terrain, adding joints to IMU and command changed 34.0% of interior decisions at the same previous offset. The p95 reduction was 1.09% with a paired 95% interval of 0.00–3.24%. With independent schedules, the reduction was also 1.09%, with an interval of −0.92% to 4.23%. Adding contacts on top of joints reduced p95 by 0.71% at the same previous offset and by 0.14% with independent schedules. Both contact intervals included zero.

On uneven terrain, adding joints to IMU and command reduced p95 by 2.40% at the same previous offset and by 2.49% with independent schedules. The corresponding intervals were 0.74–3.26% and 1.20–4.60%. This exploratory terrain subset contains only three seed batches. Intervals resample paired whole seed batches within terrain. Event counts around touchdown and command changes are descriptive. The diagnostic used previously analyzed simulation data. [Metrics](runs/sensor-decision-diagnostic-v1/metrics.json) · [Plot](runs/sensor-decision-diagnostic-v1/sensor_decisions.png) · [Decisions by slot](runs/sensor-decision-diagnostic-v1/slots.csv)

```bash
stand=projects/SharpStep-sandbox
runs="$stand/runs"
export MPLCONFIGDIR="$PWD/$stand/cache/matplotlib" OPENBLAS_NUM_THREADS=1
"$stand/cache/jeplo-venv/bin/python" -B "$stand/analyze_sensor_decisions.py" \
  "$runs/force-trigger-frozen-v1.json" "$runs/force-trigger-index-v1.json" \
  "$runs/force-trigger-confirmation-v1/frames.csv" "$runs/sensor-decision-diagnostic-repeat"
```

## Best possible simulated blur under the frame-interval limit

A retrospective analysis of the force-trigger benchmark computes the lowest attainable 95th-percentile blur when the scheduler knows the full future trajectory. It keeps the original five start times, 20 ms exposures, exactly 10 frames per second, 90–110 ms intervals, and fixed first and last offsets. It finds the smallest blur threshold for which a feasible schedule can keep at least 95% of all frames at or below that threshold. The bound and archived methods use the empirical order-statistic percentile.

| Terrain | Learned IMU + command | Best feasible p95 blur | Maximum reduction |
| --- | ---: | ---: | ---: |
| Flat and waves, 90 runs | 0.714 px | 0.620 px | 13.18% |
| Uneven, 22 runs | 0.915 px | 0.768 px | 16.13% |

Dropping the per-frame interval limit yields a further reduction of 2.03 and 1.39 percentage points respectively, measured against the learned IMU baseline in each terrain group. The bulk of the simulated opportunity is available within the original interval limit. These are exact bounds for the archived trajectories and simulated blur metric. The calculation leaves open how much of the opportunity can be predicted from live telemetry. [Bounds](runs/force-trigger-blur-bound-v1/bounds.json) · [Feasible schedules attaining the bounds](runs/force-trigger-blur-bound-v1/witness.csv)

```bash
stand=projects/SharpStep-sandbox
runs="$stand/runs"
export MPLCONFIGDIR="$PWD/$stand/cache/matplotlib" OPENBLAS_NUM_THREADS=1
"$stand/cache/jeplo-venv/bin/python" -B "$stand/analyze_sim_blur_bound.py" \
  "$runs/force-trigger-frozen-v1.json" "$runs/force-trigger-index-v1.json" \
  "$runs/force-trigger-confirmation-v1/frames.csv" "$runs/force-trigger-blur-bound-repeat"
```

## GrandTour fixed-exposure recording audit

GrandTour records an ANYmal D with robot commands, joint measurements, estimated foot contacts and synchronized cameras. Its front Tier IV HDR camera has a documented fixed 11 ms rolling-shutter exposure. Its timestamp refers to the exposure midpoint of the middle row. This audit checks whether the published front-camera timestamps admit different legal capture schedules from a shared first frame. [Camera and telemetry documentation](https://grand-tour.leggedrobotics.com/setup) · [Paper, Section 3.2.2](https://arxiv.org/html/2602.18164v1#S3.SS2.SSS2)

The three audited missions contain 11,400 frames. Consecutive gaps range from 99.937 to 100.062 ms. Every frame except a mission's last has exactly one legal successor under both 90–110 ms and 80–120 ms intervals. All policies would therefore choose the same frames if they started at a common frame. The public HDR footage can support analysis of images captured at a known exposure. The audited streams provide no variation in capture time for the SharpStep scheduling comparison. [Pinned release](https://huggingface.co/datasets/leggedrobotics/grand_tour_dataset/tree/af6b6dd6f91696f8ec8c98134e195514834911b2) · [Timing audit](runs/grandtour-cadence-audit-v1/metrics.json)

From the workspace root, fetch the three timestamp archives and reproduce the audit. The commands store the dependency and data inside the sandbox cache.

```bash
set -e
stand=projects/SharpStep-sandbox
cadence_cache="$PWD/$stand/cache/grandtour-cadence"
python_bin="$PWD/$stand/cache/jeplo-venv/bin/python"
revision=af6b6dd6f91696f8ec8c98134e195514834911b2
dataset=https://huggingface.co/datasets/leggedrobotics/grand_tour_dataset/resolve
mkdir -p "$cadence_cache"
UV_CACHE_DIR="$cadence_cache/uv" uv pip install --target "$cadence_cache/python" \
  --python "$python_bin" --no-deps numcodecs==0.16.3
archives=()
for mission in 2024-11-04-13-07-13 2024-11-18-16-59-23 2024-11-25-16-36-19; do
  archive="$cadence_cache/$mission-hdr_front.tar"
  curl -fLsS -o "$archive" "$dataset/$revision/$mission/data/hdr_front.tar"
  archives+=("$archive")
done
PYTHONPATH="$cadence_cache/python" "$python_bin" -B "$stand/check_grandtour_cadence.py" \
  "${archives[@]}"
```

## Forecasts for real fixed-exposure ANYmal images

The GrandTour experiment evaluates forecasts for the same observed captures under five combinations of robot sensors. It uses an independent camera-rig gyroscope to measure angular motion during each known 11 ms middle-row exposure. It also measures how many image features survive forward-backward tracking to the next frame using a fixed central crop. The model uses only telemetry timestamped before the 20 ms forecast lead, with an additional 5 ms input guard. The public archive provides sensor timestamps. Arrival times in a deployed controller are a separate measurement. [GrandTour setup](https://grand-tour.leggedrobotics.com/setup) · [Pinned dataset and license](https://huggingface.co/datasets/leggedrobotics/grand_tour_dataset/tree/af6b6dd6f91696f8ec8c98134e195514834911b2) · [Frozen study design](grandtour_exposure_protocol.json)

The exposure and frame cadence are common to all methods because every method predicts the same images. The primary motion measure covers middle-row angular spread. The tracking measure can also respond to the scene, translation, and motion between captures. This experiment measures forecast accuracy for observed exposures. The controlled physical pilot will measure whether changing the capture time improves the images.

The holdout contains four missions, 17,415 eligible exposure windows and 2,400 observed image pairs. Adding both joint and contact histories reduced angular forecast mean absolute error from 0.01752° to 0.01734° relative to learned IMU and command. The reduction was 1.01% with a descriptive 95% paired mission-bootstrap interval of 0.39–1.58%. The intervals for joints and contacts individually included zero. The constant-rate gyro forecast had the lowest error at 0.01026° and led on each mission. For next-frame tracking, the full model's error was 21.71 percentage points versus 20.74 for learned IMU and command. This corresponds to a 4.67% relative increase in error, with the equivalent reduction interval spanning −21.42% to 7.24%. The four missions limit inference to similar conditions. [Holdout metrics](runs/grandtour-exposure-holdout-v1/metrics.json) · [Forecast errors](runs/grandtour-exposure-holdout-v1/forecast_mae.png) · [Per-frame forecasts](runs/grandtour-exposure-holdout-v1/predictions.csv) · [Training manifest](runs/grandtour-exposure-frozen-v1/frozen.json)

```bash
set -e
stand=projects/SharpStep-sandbox
python_bin="$PWD/$stand/cache/jeplo-venv/bin/python"
data_cache="$PWD/$stand/cache/grandtour-exposure"
runs="$PWD/$stand/runs"
export PYTHONPATH="$PWD/$stand/cache/grandtour-cadence/python"
export MPLCONFIGDIR="$PWD/$stand/cache/matplotlib" OPENBLAS_NUM_THREADS=1
"$python_bin" -B "$stand/grandtour_read.py" "$data_cache" train
"$python_bin" -B "$stand/grandtour_exposure.py" calibrate "$data_cache" "$runs/grandtour-exposure-frozen-repeat"
"$python_bin" -B "$stand/grandtour_read.py" "$data_cache" holdout
"$python_bin" -B "$stand/grandtour_exposure.py" confirm "$data_cache" "$runs/grandtour-exposure-repeat" \
  --frozen "$runs/grandtour-exposure-frozen-repeat"
```

The preceding cadence audit installs the local Numcodecs dependency used here. The study cache contains the pinned telemetry archives and the prespecified front-camera frames. The raw data are from the GrandTour authors and released under CC BY-SA 4.0.

## Scheduling replay against a constant-rate gyro on ANYmal

This experiment uses the strong constant-rate angular forecast from the fixed-exposure test as the starting point. Each learned model predicts a correction to that forecast. The sensor variants receive the same past angular-rate magnitude, and joints and estimated foot contacts are added individually and together. At each eligible start, the scheduler triggers if the predicted score is low enough. The threshold for each model is selected on two validation missions. Models and thresholds are frozen before evaluation on five new missions.

All schedules use nominal 11 ms exposures, exactly 10 frames per second and 90–110 ms gaps within each complete 12-second episode. An independent 500 Hz gyro measures the camera mount's angular motion during the proposed exposure windows. The robot camera recorded one fixed sequence. The alternative capture windows in this replay represent measured motion at different times and do not have alternate captured images. The metric covers rotation during the proposed middle-row exposure. [GrandTour sensor setup](https://grand-tour.leggedrobotics.com/setup) · [Frozen study design](grandtour_angular_schedule_protocol.json)

The five held-out missions retained 165 of 167 episodes and 19,800 exposures per method. The full model reduced p95 angular spread by 1.94% compared with periodic capture, with a descriptive paired 95% interval of 0.54–2.55%. Its reduction relative to learned IMU and command was 0.05%, with an interval of −0.21% to 0.26%. Relative to the constant-rate gyro trigger it was −0.19%, with an interval of −0.55% to 0.18%. Joint-only and contact-only additions also had intervals spanning zero versus learned IMU and command. The joint, contact and full variants chose different offsets from that learned baseline in 0.78%, 0.51% and 0.77% of interior slots respectively. These results describe the locked sequential threshold policy and these missions. [Holdout metrics](runs/grandtour-angular-schedule-holdout-v1/metrics.json) · [Plot](runs/grandtour-angular-schedule-holdout-v1/p95_schedule.png) · [Exposure choices](runs/grandtour-angular-schedule-holdout-v1/selected_windows.csv) · [Calibration and thresholds](runs/grandtour-angular-schedule-frozen-v1/frozen.json)

```bash
set -e
stand=projects/SharpStep-sandbox
python_bin="$PWD/$stand/cache/jeplo-venv/bin/python"
data_cache="$PWD/$stand/cache/grandtour-exposure"
runs="$PWD/$stand/runs"
export PYTHONPATH="$PWD/$stand/cache/grandtour-cadence/python"
export MPLCONFIGDIR="$PWD/$stand/cache/matplotlib" OPENBLAS_NUM_THREADS=1
for split in train validation; do
  "$python_bin" -B "$stand/grandtour_angular_schedule.py" fetch "$data_cache" "$split"
done
"$python_bin" -B "$stand/grandtour_angular_schedule.py" calibrate "$data_cache" "$runs/grandtour-schedule-frozen-repeat"
"$python_bin" -B "$stand/grandtour_angular_schedule.py" fetch "$data_cache" holdout
"$python_bin" -B "$stand/grandtour_angular_schedule.py" confirm "$data_cache" "$runs/grandtour-schedule-repeat" \
  --frozen "$runs/grandtour-schedule-frozen-repeat"
```

### How much headroom remains on the ANYmal recording

A retrospective bound uses all future gyro measurements to find the lowest achievable p95 angular spread on the same 19,800 windows. The calculation keeps 11 ms exposure, exactly 10 FPS, 90–110 ms frame intervals, and fixed centre endpoints for every episode. It matches all archived policy choices and angular measurements against the original candidate grid before solving for the optimum.

The constant-rate gyro trigger achieved 0.08449° pooled p95. The best feasible schedule reached 0.07460°, an **11.71%** reduction on the archived motion. When computed separately for each mission, the achievable reduction ranged from **5.85% to 17.62%**. Removing the frame-interval limit produced only another **0.87 percentage points** of pooled reduction relative to the gyro trigger. The bound assumes access to future motion. It measures the available opportunity on this grid and leaves open how much live sensors could predict or how much optical blur could be reduced. [Bounds](runs/grandtour-angular-schedule-bound-v1/bounds.json) · [Plot](runs/grandtour-angular-schedule-bound-v1/hindsight.png) · [Schedule attaining the pooled bound](runs/grandtour-angular-schedule-bound-v1/witness.csv)

Using the environment from the preceding experiment, reproduce the bounds with:

```bash
"$python_bin" -B "$stand/analyze_grandtour_schedule_bound.py" "$data_cache" \
  "$runs/grandtour-angular-schedule-frozen-v1" "$runs/grandtour-angular-schedule-holdout-v1" \
  "$runs/grandtour-angular-schedule-bound-repeat"
```

## Ranking exposure starts from a single early forecast

This replay tests whether joints and estimated foot contacts matter more when the scheduler ranks all feasible starts at once. Every learned variant uses the same early measurement cutoff. The model predicts which start is likely to reduce motion above a high-spread threshold estimated from training. The comparator is the previously frozen constant-rate gyro trigger, which may read the gyro later as it considers each candidate. Capture windows are 11 ms at 10 FPS, with 90–110 ms gaps and the same endpoints for every method.

The five test missions are separate from the earlier GrandTour studies. The initially listed RIV-1 archives were absent from the pinned release, so SNOW-2 replaced that mission based on channel availability before any scores were computed. GrandTour describes the test environments in its mission table. The reference measures actual camera-mount rotation at each proposed start. The alternate exposures were evaluated from motion recordings. [GrandTour mission table](https://arxiv.org/html/2602.18164v1#S4.T3) · [Locked protocol](grandtour_early_rank_protocol.json)

The five missions retained 157 of 161 complete episodes and 18,840 windows per method. Adding both signals changed 59.45% of interior capture choices relative to the ranked IMU and command model. The pooled p95 reduction was 0.014%, with a descriptive paired 95% interval of −1.12% to 1.39%. The joint-only estimate was −0.36% and the contact-only estimate was 0.43%, with both intervals spanning zero. The full model's reduction relative to the sequential constant-rate gyro was −1.07%, with an interval of −2.45% to 0.02%. Motion subsets are descriptive and results are reported per mission. [Holdout metrics](runs/grandtour-early-rank-holdout-v1/metrics.json) · [Plot](runs/grandtour-early-rank-holdout-v1/p95_ranked.png) · [Selected windows](runs/grandtour-early-rank-holdout-v1/selected_windows.csv)

```bash
set -e
stand=projects/SharpStep-sandbox
python_bin="$PWD/$stand/cache/jeplo-venv/bin/python"
data_cache="$PWD/$stand/cache/grandtour-exposure"
runs="$PWD/$stand/runs"
export PYTHONPATH="$PWD/$stand/cache/grandtour-cadence/python"
export MPLCONFIGDIR="$PWD/$stand/cache/matplotlib" OPENBLAS_NUM_THREADS=1
prior="$runs/grandtour-angular-schedule-frozen-v1"
calibration="$runs/grandtour-early-rank-frozen-repeat"
"$python_bin" -B "$stand/grandtour_early_rank.py" freeze "$data_cache" "$calibration" "$prior"
mapfile -t test_missions < <("$python_bin" -c 'import json,sys; print(*json.load(open(sys.argv[1]))["holdout"], sep="\n")' \
  "$stand/grandtour_early_rank_protocol.json")
revision=af6b6dd6f91696f8ec8c98134e195514834911b2
for mission in "${test_missions[@]}"; do
  mkdir -p "$data_cache/$mission"
  for stream in hdr_front stim320_imu anymal_imu anymal_command_twist anymal_state_state_estimator; do
    target="$data_cache/$mission/$stream.tar"
    if [ ! -f "$target" ]; then
      curl -fLsS --retry 2 -o "$target.partial" \
        "https://huggingface.co/datasets/leggedrobotics/grand_tour_dataset/resolve/$revision/$mission/data/$stream.tar"
      mv "$target.partial" "$target"
    fi
  done
done
"$python_bin" -B "$stand/grandtour_early_rank.py" confirm "$data_cache" "$runs/grandtour-early-rank-repeat" "$prior" \
  --frozen "$calibration"
```

## Seven-method camera pilot with the late gyro reference

The version 3 pilot adds `late_gyro` to the six existing policies. It compares all seven on each route at a matched 20 ms exposure and 10 FPS, with the same start candidates and guard. The gyro threshold, camera lead, polling margin and sample-age limit come from the physical pilot and are fixed before the held-out captures. A complete order cycle uses 14 route blocks. A pilot can select a single block. [Pilot protocol](physical_capture_gyro_protocol.json)

The telemetry format retains `time_s` for sampling and `available_s` for delivery. A `decision_s` event opens each 100 ms slot. For `late_gyro`, the adapter then calls `LateGyro.next_poll_s()` to obtain the opening of the next candidate's polling window. It records the actual `evaluation_s` and uses fresh samples available by that time. The window closes at the candidate's start minus the required lead. The same polling margin is included in the minimum candidate offset for all methods. Stop polling a slot once a request is emitted. The result carries the slot anchor and the actual evaluation time.

The comparison command reconstructs every request from its recorded telemetry, pairs each exposure with its independently identified image, and checks measured exposure, cadence and trigger order. `--timing-only` runs these checks before scoring pixels. The full comparison reports the matched difference in feature-track survival against the late gyro trigger and the other references. [Pilot implementation](late_gyro_capture.py)

The dry run used archived Go2 telemetry and synthetic camera edges and images. It matched 112 frames across seven methods, verified the balanced order, rejected a trigger before its recorded evaluation, and rejected an omitted evaluation. The older six-method plan still replays through its original commands. [Dry-run verification](runs/late-gyro-camera-dryrun-v1/verification.json)

```bash
stand=projects/SharpStep-sandbox
runs="$stand/runs"
metadata="$runs/exposure-novelty-train-flat.H3R1ifys/data/metadata.json"
export MPLCONFIGDIR="$stand/cache/matplotlib" OPENBLAS_NUM_THREADS=1
"$stand/cache/jeplo-venv/bin/python" -B "$stand/verify_late_gyro_capture.py" \
  "$runs/novelty-frozen-v1" "$metadata" "$runs/force-trigger-frozen-v1.json" \
  "$runs/exposure-novelty-confirm-flat.I5xGZ48n/data/trajectories.npz" "$runs/late-gyro-camera-dryrun-repeat"
```

Use `late_gyro_capture.py plan --help` to create a plan with the measured hardware settings. The live stream and file replay share the `replay` command or the `stream_requests` interface. The robot and camera adapter provide the slot and candidate events and consume requests. The comparison accepts measured camera edges and the frame index through `late_gyro_capture.py compare`.

### Calibrate the late gyro threshold before the held-out captures

Save the timestamped gyro from a timing pilot with the planned slot anchors, candidate lead and polling margin. Continue recording gyro through the last slot's possible exposure. The calibrator uses the sample and delivery timestamps to replay the trigger at the earliest allowed poll time. It selects the threshold with the lowest p95 angular spread from nine pilot-only quantiles. This is a calibration from measured motion. Feature tracking remains the outcome of the separate held-out camera test.

The calibration file records the threshold grid, selected threshold, timing settings, sensor layout hash and pilot trace hashes. The held-out `plan` command reads its threshold from this file. The `compare` command checks the binding again and rejects a held-out telemetry file that reuses a calibration trace. Use the same frozen sensor metadata and timing settings throughout. [Calibration and comparison tool](calibrate_physical_gyro.py)

The following commands reproduce the software fixture from the workspace root. For a physical study, use the measured hardware timings and its own calibration logs.

```bash
stand=projects/SharpStep-sandbox
runs="$stand/runs"
fixture="$runs/physical-gyro-calibration-dryrun-v1"
metadata="$runs/exposure-novelty-train-flat.H3R1ifys/data/metadata.json"
py="$stand/cache/jeplo-venv/bin/python"
export MPLCONFIGDIR="$stand/cache/matplotlib" OPENBLAS_NUM_THREADS=1
"$py" -B "$stand/calibrate_physical_gyro.py" calibrate "$metadata" repeat_calibration.json \
  "$fixture/pilot-0.jsonl" "$fixture/pilot-8.jsonl" "$fixture/pilot-17.jsonl" \
  --frames 16 --exposure-tol 0.1 --timing-tol 0.1 --start-tol 1 \
  --lead-ms 5 --sample-age-ms 6 --margin-ms 0.5
"$py" -B "$stand/calibrate_physical_gyro.py" plan "$runs/novelty-frozen-v1" "$metadata" \
  repeat_calibration.json repeat_plan.json --surfaces flat --profiles steady
```

The fixture selected the same threshold byte for byte on replay. It then exercised a 14-block held-out plan with 98 runs and 1,568 synthetic frames. The comparison rejected both an altered threshold and reused pilot telemetry. [Verification](runs/physical-gyro-calibration-dryrun-v1/verification.json) · [Calibration grid](runs/physical-gyro-calibration-dryrun-v1/calibration.json) · [Held-out plan](runs/physical-gyro-calibration-dryrun-v1/heldout-plan.json)
