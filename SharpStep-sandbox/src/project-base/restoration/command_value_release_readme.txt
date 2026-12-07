SharpStep Go2 command-value study

Extract the core ZIP and all dataset ZIP volumes into a common parent folder.
Each ZIP places files under SharpStep-Go2-command-value. The core ZIP works
on its own for statistical replay and the six-clip Mitsuba restoration check.
The dataset volumes supply the independent Go2 benchmark frames. Verify
the ZIPs with the adjacent SHA256SUMS. After extraction, run sha256sum -c on
the files in checksums/ from the package root to verify individual members.
The longer-shutter companion uses the same package root. Extract its core
archive there to add optical/report.txt and the manuscript's optical section.
Its data volumes support full replay with the matched nominal dataset volumes.
For an automated integrity and statistical replay check from the downloaded
ZIPs, run the following command from the extracted package root. Pass the
directories containing each volume set and its archives.json and SHA256SUMS.
Omit --optical when checking the nominal release by itself.
The audit also recomputes the command, sensor stress and image headroom
summaries and regenerates the bilingual nominal report and manuscript tables.

  python analysis/audit_command_value_release.py --nominal /path/to/nominal-zips \
      --optical /path/to/optical-zips --check-volume-hashes --output release-audit.json

Contents
  report.txt                Full report in English and Russian
  analysis/command_value_manuscript.tex and *.generated.tex
                            Manuscript and generated result tables
  freeze/                   Pre-recording protocol, source, weights and motion fits
  scoring-amendment/        Checksummed sign correction documented before result access
  recordings/               Raw Isaac Sim motion and controller logs, including donors
  dataset/                  Manifest and matched Go2 camera frames
  results/                  Frame audit, raw per-policy metrics and verified decision
  figures/                  Figures made from the verified result
  development/              Training, calibration, headroom and external replay evidence
  transfer/                 Six Mitsuba clips and the independent-renderer results

Build the manuscript from the package root after extracting the nominal and
optical core ZIPs. The generated figures and results are loaded from that root.

  cp analysis/command_value_manuscript.tex command-value-paper.tex
  tectonic command-value-paper.tex

Each dataset NPZ contains sharp target, blur_only, rolling_only and combined
RGB frames in uint8 [frame, y, x, rgb] format. reference_s is the time of the
center-row exposure midpoint. frame_ready_s is simulated decoded RGB
availability. Times are seconds within the Isaac Sim recording.
depth is camera-forward optical depth at the reference time in meters.
row_grid is ground-truth reference-to-scan pixel (x, y) mapping.
row_visible marks projections that pass the geometric visibility check.
Only the labeled oracle branches receive exact simulator pose or depth.

Recompute the primary statistical decision from the saved policy measurements
  Python 3.11+ and NumPy are sufficient. Run from the package root.

  python analysis/replay_command_value.py --freeze freeze --output reproduced-frontier.json decision \
      --measurements results/adaptive-wait.json --manifest dataset/manifest.json \
      --scoring-amendment scoring-amendment

  Compare reproduced-frontier.json with results/frontier-corrected.json.
  If study-summary.json records incomplete primary tracking coverage, the
  frozen stopping rule withholds the primary decision. Use the per-run
  measurements and the coverage table to inspect the missing comparisons.

  Recreate the frozen fixed-wait queue audit from its per-frame timing ledger.

  python analysis/audit_restoration_timing.py --freeze freeze --manifest dataset/manifest.json \
      --timing results/latency-covered.json --output reproduced-timing-audit.json

  Audit turn-onset poses and waiting decisions against data sampled from their
  delivered prefixes. This uses the full nominal dataset and the frozen model.

  PYTHONPATH="$PWD/freeze/source:$PWD/freeze/source/restoration" \
    python analysis/audit_causal_replay.py --command-value --turn-onset --freeze freeze \
      --dataset dataset --recordings recordings --output reproduced-turn-onset-causality.json

Recompute the longer-shutter decision from archived measurements
  The core archives suffice to replay the decision from the per-run outcomes.

  python optical/replay_optical_headroom.py --experiment optical --output reproduced-optical-bounds.json

  With the matched nominal and longer-shutter frame volumes extracted, also
  rebuild the per-run outcomes from saved feature tracks and per-frame timing
  and PSNR. This checks equality of the sharp RGB, depth and reference times between
  the two shutter settings. It reads the extracted images using NumPy.

  python optical/analysis-freeze/score_optical_headroom.py --experiment optical \
      --nominal dataset --output reproduced-optical-result.json

  Compare reproduced-optical-result.json with optical/result.json.

Replay restoration from lossless RGB and telemetry with the bundled weights
  Also install SciPy, OpenCV and PyTorch for your platform. The CPU command
  works without Isaac Sim or an NVIDIA GPU. The original image scoring used
  CUDA mixed precision. Minor differences in CPU inference are expected.

  python analysis/replay_command_value.py --freeze freeze --output reproduced-transfer.json restore \
      --dataset transfer/dataset --recordings recordings --pairs transfer/event-pairs.json \
      --split validation --device cpu

  The same command with --dataset dataset --pairs results/event-pairs.json
  --split confirmation replays the independent frames after data extraction.
  Change --device to cuda if supported. The saved latency values include
  measured host/GPU computation and replayed waits and queueing. Fresh latency
  measurements depend on the machine, software, and system load.

  The original timing ran on a shared GPU. The timing-sensitivity folder
  contains a supplementary test with paired timing of successive branch calls.
  With the nominal frames extracted and a CUDA environment for the frozen model,
  run from the package root.

  PYTHONPATH="$PWD/freeze/source:$PWD/freeze/source/restoration" \
    python timing-sensitivity/check_interleaved_timing.py --freeze freeze \
      --plan timing-sensitivity/plan.json --dataset dataset --recordings recordings \
      --output repeated-immediate-timing.json

  The timing-sensitivity result ZIP adds the matched statistics and bilingual
  report to that folder. Both sets of intervals can be rebuilt from the
  included raw timing measurements after extracting the result ZIP.

  PYTHONPATH="$PWD/timing-sensitivity:$PWD/freeze/source:$PWD/freeze/source/restoration" \
    python analysis/summarize_interleaved_timing.py --trial .

  To re-render the six Mitsuba clips, install Mitsuba and its Dr.Jit dependency.
  This check used Mitsuba 3.9.1 and Dr.Jit 1.5.0 with the llvm_ad_rgb backend.

  export PYTHONPATH="$PWD/freeze/source:$PWD/freeze/source/restoration"
  python analysis/mitsuba_realism.py --recordings recordings --output reproduced-mitsuba \
      --seeds 7462 7471 7481 --profiles turn speed_change --duration 1.5

Re-render and fit from the development trajectories
  Start at the package root. Use the frozen renderer and the training
  protocol in development/training. The source script accepts --device cpu
  for rendering. Training at confirmation resolution is faster with CUDA.

  export PYTHONPATH="$PWD/freeze/source"
  python freeze/source/restoration/paired_benchmark.py --recordings recordings \
      --source-prefix exposure-restoration-state- --protocol development/training/render.json \
      --output reproduced-training --device cuda

  The RGB model used the 0.8–6.3 s, 384×216 clips. The motion estimators and
  waiting policies used the same training trajectories sampled at 1.5–7.5 s
  in the earlier 192×108 protocol. Reconstruct that timing manifest with
  the same renderer and freeze/source/restoration/state_benchmark_protocol.json.
  For the reproduced motion timing dataset, run the following commands.

  python freeze/source/restoration/paired_benchmark.py --recordings recordings \
      --source-prefix exposure-restoration-state- --protocol freeze/source/restoration/state_benchmark_protocol.json \
      --output reproduced-motion-training --device cuda
  python freeze/source/restoration/fit_control_library.py --dataset reproduced-motion-training \
      --recordings recordings --wait-budgets-ms 0 5 10 15 25 --conditions 10Hz_20ms \
      --stance-rate-hz 100 --stance-delay-ms 5 --output reproduced-motion-primary
  python freeze/source/restoration/fit_control_library.py --dataset reproduced-motion-training \
      --recordings recordings --wait-budgets-ms 0 --conditions 200Hz 50Hz_20ms \
      --stance-rate-hz 100 --stance-delay-ms 5 --output reproduced-motion-secondary
  python freeze/source/restoration/fit_matched_wait.py --dataset reproduced-motion-training \
      --recordings recordings --motion-library reproduced-motion-primary --output reproduced-policy
  python freeze/source/restoration/train_hybrid.py --dataset reproduced-training --recordings recordings \
      --motion-library freeze/motion --output reproduced-image-model --device cuda \
      --modes guided_kinematic_sensor_residual --steps 600 --batch 6 --evaluation-stride 12 \
      --cases 10Hz_20ms-wait0 10Hz_20ms-wait25 50Hz_20ms-wait0 200Hz-wait0

  The motion fits reproduced to floating-point precision and the RGB checkpoint
  reproduced byte-for-byte on the pinned image and device. See the two
  comparison JSON files in development/training. To reproduce the raw
  measurements, run the frozen scoring script with the same Isaac image and
  isolated binds, or run its Python stages with the corresponding package
  folders. Rendering and model replay require only the distributed trajectories.
  Generating new trajectories requires Isaac Sim, the Go2 asset and gait policy,
  and the IsaacLab task runtime referenced by freeze/provenance.json.
  analysis/resume_command_value_confirmation.py can run the frozen scoring
  commands in Docker beginning at a completed-stage boundary. Use
  --from-stage render with a fresh output folder. To restart from an existing
  output folder after a terminal failure, choose the first stage to rerun.
  --print-command displays the exact reused blocks for verification.

External data
  The real-motion replay uses ANYmal GrandTour, data revision
  af6b6dd6f91696f8ec8c98134e195514834911b2. See the project's dataset page at
  https://grandtour.leggedrobotics.com/dataset and the recorded mission lists
  in development/external. The package includes the summaries and frozen
  evaluator, with raw recordings available from the original data publisher.
  For this replay the entry points also use NumCodecs, fsspec, h5py and
  hdf5plugin. The download helper uses curl for archived telemetry channels.
  Fetch both splits or point the commands at an existing copy of that revision.
  The clock audit counts the fetched front-camera images. The motion replay
  uses the camera timestamps and inertial, command and estimator channels.

  export PYTHONPATH="$PWD/development/external/source:$PWD/freeze/source"
  python development/external/source/grandtour_read.py external-cache train
  python development/external/source/grandtour_read.py external-cache holdout
  python freeze/source/restoration/replay_external_commands.py --cache external-cache \
      --output reproduced-grandtour-motion.json
  python freeze/source/restoration/audit_external_command_clock.py --cache external-cache \
      --output reproduced-grandtour-clock.json


Исследование SharpStep на Go2 о вкладе команд контроллера

Распакуйте основной ZIP и все ZIP с данными в одну папку. Каждый архив
содержит файлы внутри SharpStep-Go2-command-value. Основного ZIP достаточно
для пересчёта статистики и проверки восстановления на шести клипах Mitsuba.
В томах с данными лежат кадры независимого теста Go2. Проверьте ZIP по
соседнему файлу SHA256SUMS. После распаковки запустите sha256sum -c для файлов
в checksums/ из корня пакета, чтобы проверить содержимое каждого архива.
Дополнение о более длинной выдержке использует тот же корень пакета.
Распакуйте туда основной архив дополнения, чтобы добавить optical/report.txt
и раздел о настройках съёмки в рукопись. Для полного воспроизведения нужны
тома с оптическими данными и соответствующие тома основного набора.
Команда автоматической проверки приведена в английском разделе выше. Она
также пересчитывает результаты сравнения команд, стресс-тестов датчиков и
оценки запаса улучшения изображения. Затем она заново формирует основной
двуязычный отчёт и таблицы для рукописи.

Содержимое
  report.txt                Полный отчёт на английском и русском
  analysis/command_value_manuscript.tex и *.generated.tex
                            Рукопись статьи и таблицы результатов
  freeze/                   Протокол до записи, код, веса моделей и оценки движения
  scoring-amendment/        Поправка знаков с контрольной суммой, внесена до просмотра результатов
  recordings/               Журналы движения и контроллера Isaac Sim, включая траектории-доноры
  dataset/                  Манифест и парные кадры Go2
  results/                  Проверка кадров, исходные метрики по политикам и проверенный вывод
  figures/                  Графики по проверенному результату
  development/              Материалы обучения, калибровки, оценки запаса и внешнего воспроизведения
  transfer/                 Шесть клипов Mitsuba и результаты независимого рендера

Каждый NPZ содержит резкую цель target и кадры blur_only, rolling_only,
combined в формате uint8 [кадр, y, x, rgb]. reference_s — середина
выдержки центральной строки. frame_ready_s — модельное время готовности
декодированного кадра. Время указано в секундах относительно записи Isaac Sim.
depth — глубина вдоль оптической оси в метрах на момент эталона. row_grid —
истинное отображение эталонных координат в построчно считанный кадр
в порядке (x, y). row_visible отмечает точки, прошедшие проверку видимости.
Точные позу и глубину симулятора получает только явно помеченный эталонный метод.

Пересчёт первичного статистического вывода
  Достаточно Python 3.11+ и NumPy. Из корня пакета выполните команду
  из раздела Recompute the primary statistical decision выше. Сравните
  reproduced-frontier.json с results/frontier-corrected.json. Если в
  study-summary.json указано, что не все прогоны дали пригодные первичные
  треки, зафиксированное правило запрещает окончательный вывод по основному
  сравнению. Число пригодных треков по каждому прогону сохранено вместе с метриками.

Повторный расчёт вывода для более длинной выдержки
  Основных архивов достаточно для пересчёта вывода по результатам отдельных
  прогонов. Первая команда приведена в разделе Recompute the longer-shutter
  decision выше. После распаковки томов с кадрами обоих режимов вторая команда
  заново вычисляет результаты прогонов по сохранённым трекам, покадровым
  замерам задержки и PSNR. Она проверяет совпадение резких RGB-эталонов,
  глубины и времён эталона между двумя режимами. Для расчёта нужен NumPy.
  Сравните reproduced-optical-result.json с optical/result.json.

Воспроизведение восстановления по кадрам и телеметрии
  Установите также SciPy, OpenCV и PyTorch для своей платформы. Команда CPU
  из раздела Replay restoration выше работает без Isaac Sim и видеокарты
  NVIDIA. В оригинальном тесте изображения оценивались на CUDA в смешанной
  точности, поэтому возможны небольшие численные отличия на CPU. С параметрами
  --dataset dataset --pairs results/event-pairs.json --split confirmation та же
  команда обрабатывает независимые кадры после распаковки томов. При наличии
  CUDA можно указать --device cuda. Задержка складывается из измеренного времени
  вычислений на CPU и GPU и моделируемых ожидания и очереди. При повторном замере
  задержка зависит от машины, программного окружения и загрузки системы.

  Для повторного рендера шести клипов Mitsuba установите Mitsuba и её зависимость
  Dr.Jit и используйте команду из английского раздела. Проверка выполнена
  с Mitsuba 3.9.1 и Dr.Jit 1.5.0 на бэкенде llvm_ad_rgb.

Повторный рендеринг и обучение по траекториям разработки
  Из корня пакета запустите команды из раздела Re-render and fit выше.
  Рендерер поддерживает --device cpu. Для обучения в разрешении независимого
  теста предпочтительна CUDA. Сеть RGB обучали на кадрах 384×216 с интервалом
  0.8–6.3 с. Оценщики движения и политики ожидания обучали на тех же траекториях
  с интервалом 1.5–7.5 с по более раннему протоколу 192×108. Для него создайте
  папку reproduced-motion-training тем же рендерером и с протоколом
  freeze/source/restoration/state_benchmark_protocol.json. Команды обучения
  приведены в английском разделе выше. Оценки движения воспроизвелись с
  точностью вычислений, а файл весов RGB совпал побайтово на зафиксированной
  версии окружения и видеокарте. Два JSON с результатами проверки лежат в
  development/training. Исходные метрики
  можно воспроизвести в той же версии Isaac с изолированными монтированиями либо
  запустить Python-этапы с соответствующими папками пакета. Для рендера и
  воспроизведения модели достаточно траекторий из пакета. Для записи новых
  траекторий нужны Isaac Sim, модель Go2 с политикой ходьбы и задача IsaacLab,
  указанная в freeze/provenance.json.
  analysis/resume_command_value_confirmation.py запускает зафиксированные
  команды оценки в Docker с выбранного этапа. Для нового рендера укажите
  --from-stage render и новую выходную папку. После завершившегося сбоя с уже
  готовыми файлами укажите первый этап, который нужно повторить. Параметр
  --print-command показывает точные команды для проверки.

Внешние данные
  Проверка на движении реального робота использует ANYmal GrandTour, ревизию
  af6b6dd6f91696f8ec8c98134e195514834911b2. Описание набора есть на
  https://grandtour.leggedrobotics.com/dataset, списки использованных записей
  находятся в development/external. В пакет входят сводки и зафиксированный
  оценщик. Исходные записи доступны у авторов GrandTour.
  Для воспроизведения нужны также NumCodecs, fsspec, h5py и hdf5plugin.
  Скрипт загрузки использует curl для архивов телеметрии. Загрузите обе части
  набора или укажите существующую копию той же ревизии. Проверка временных
  меток считает загруженные изображения передней камеры, а оценка движения
  использует метки камеры, сигналы IMU, команды и каналы оценщика состояния.
  Команды приведены в английском разделе External data выше.
