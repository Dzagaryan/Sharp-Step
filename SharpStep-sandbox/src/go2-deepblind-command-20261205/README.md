# DeepBlind, датчики и команды Go2

Каталог содержит исследование восстановления полного кадра в линейном RGB8 после закрытия затвора. Итоговый PDF экспортируется в `/home/robotics/humanoid_ws/exports/SharpStep-Go2-DeepBlind-команды-2026-12-05.pdf`. Единая таблица выбранных моделей с MSE, PSNR, SSIM, числом параметров, временем и интервалами лежит в `results/main-table.csv`. Файл `headline.json` содержит две главные оценки, а `results/fresh/gains.csv` — все парные интервалы.

## Материалы

- `protocol.txt`, `freeze.json`, `experiment_log.txt` и `literature.txt` документируют критерии, даты решений, вмешательства, неудачные попытки и предшествующие работы.
- `design.json`, `routes.json` и такие же файлы в `reversal/` дают все seed, семейства, ветви, команды и номера кадров. Соседний архив `../go2-deblur-multimodal-20261204/` хранит неизменённые обучающие/валидационные данные, прежние веса и программы формирования оптики. Первичные авторские веса находятся в `../go2-published-baselines.uqFOEQkd/DeepBlind.hdf5`.
- `physical/` и `reversal/physical/` содержат сигнал на проводе, команды, измерения и эталонные позы. Директории `*.attempt-*` хранят прерванные попытки отдельно от завершённых записей. `dataset/`, `coldstart/` и одноимённые каталоги репликации хранят полные RGB8, эталоны и признаки.
- `training-config.json` фиксирует бюджет настройки и маски. `results/trials.csv` собирает все обученные варианты, их параметры, валидационную MSE, время обучения и путь к весам.
- `predictors/` содержит окончательные и кросс-валидированные предсказатели. `fits/<архитектура>-<A–D>-<seed>/best.pt` хранит лучшие по валидации веса каждой серии, включая неудачные. `history.json` внутри каждого запуска даёт три точки обучения. Пути к двенадцати выбранным комплектам весов и их SHA-256 собраны в `results/selected-weights.csv`. Зафиксированные версии всех сравниваемых моделей перечислены в `freeze.json`.
- `scores/{fresh,reversal}/` и `cold-scores/{fresh,reversal}/` содержат покадровую ошибку и принадлежность к подгруппам. Имя CSV задаёт модель, seed и вмешательство. В основных строках есть MSE, PSNR, SSIM. В опытах с фиксированными весами основная величина — MSE. `geometry-results/` содержит прогноз следа отдельно от RGB. `interventions/` хранит альтернативные признаки и таблицы доноров.
- `results/<выборка>/main.csv`, `gains.csv`, `groups.csv`, `family-means.csv`, `seed-means.csv`, `gains-by-seed.csv` описывают рабочее окно 8–149. `full-stream-*.csv` включают также кадры 0–7 и дают выбранные A–D на полном потоке.
- В `results/matched-route-inputs.csv` для стр. 2 приведены входы обеих версий DeepBlind, выход, абсолютные MSE и три последовательных сравнения при одной надстройке. При сборке отчёта `matched_route_inputs.py` использует надстройку выбранного сенсорного варианта C и при необходимости досчитывает первые восемь кадров сохранёнными весами.
- `results/archived-comparison.csv` сопоставляет все 14 моделей прежнего отчёта с выбранными новыми версиями на одних и тех же сильных кадрах. Дополнительные покадровые оценки хранятся в `archived-matrix/`.
- `architecture-control/gains.csv` сопоставляет новый RGB-вариант с прежней архитектурой при одинаковом обучении. `results/stress-components.csv` и `stress-scores/` разделяют задержку, шум и потери. Момент добавления этих вторичных проверок указан в `architecture_control.txt` и `stress-components-protocol.txt`.
- `environment.json` и `sha256-files.csv` фиксируют версии и контрольные суммы локальных входов, программ и весов.
- `profile.json`, `input-audit.json`, `verification.json`, `examples/` и `report.html` дают время работы, проверки, одинаковые фрагменты изображений и доступную для поиска версию отчёта.

## Воспроизведение на этом ПК

Рабочий каталог и интерпретатор заданы ниже. Физические маршруты строятся в IsaacLab/PhysX с установленными ресурсами Go2. Для вычислений используется PyTorch 2.7.0+cu128 и RTX 5090. Для экспорта PDF нужен Google Chrome. В проверке PDF используются pdfinfo и pdftotext.

```bash
cd /home/robotics/humanoid_ws/projects/SharpStep-sandbox/runs/go2-deepblind-command-20261205
py=/home/robotics/dojo-robodojo/miniconda3/envs/robodojo/bin/python
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
"$py" -Bu replay.py
"$py" -Bu acquire.py run
"$py" -Bu build_fresh.py
"$py" -Bu reversal.py run
"$py" -Bu motion.py
"$py" -Bu interventions.py validation
"$py" -Bu interventions.py fresh
"$py" -Bu interventions.py reversal
"$py" -Bu coldstart.py build fresh
"$py" -Bu coldstart.py build reversal
"$py" -Bu audit_inputs_study.py
"$py" -Bu coverage.py
"$py" -Bu geometry_study.py validation
"$py" -Bu validation_archive.py
"$py" -Bu fit_study.py
"$py" -Bu expand_search.py
"$py" -Bu lock_selection.py
"$py" -Bu architecture_control.py train
"$py" -Bu lock_control.py
"$py" -Bu architecture_control.py reversal
"$py" -Bu architecture_control.py fresh
"$py" -Bu trial_index.py
"$py" -Bu stress_components.py prepare
"$py" -Bu stress_components.py eval
"$py" -Bu archived_matrix.py fresh
"$py" -Bu archived_matrix.py reversal
./confirmation.sh
"$py" -Bu provenance_study.py
```

Команды возобновляют завершённые артефакты. Для полного независимого переобучения создайте соседний каталог на том же уровне дерева runs, скопируйте в него файлы *.py, *.sh и *.txt из корня этого запуска, затем выполните команды в новом каталоге. В первом вызове cd укажите новый путь. Для независимого переобучения задайте другой путь экспорта командой `export SHARPSTEP_REPORT_PATH="$PWD/report-retrained.pdf"`, чтобы сохранить оба отчёта. Имена и SHA-256 в исходном каталоге относятся к выпущенным весам. CUDA grid_sample при обратном проходе может давать небольшие различия между независимыми обучениями на одном seed. Оценивание использует сохранённые веса, весь поток и фиксированные выборки bootstrap. Для повторного пересчёта только статистики и отчёта:

```bash
"$py" -Bu summary_stats.py
"$py" -Bu complete_stream.py
"$py" -Bu report_study.py
"$py" -Bu verify_study.py
```

## Восстановление одного кадра

`deploy.py` принимает один линейный RGB8 PNG, центр экспозиции в секундах и лог робота. Вариант A работает с одним изображением. Для D можно передать проводной пакет уже доставленного плана через `--wire`. В наборе примеров сохранён полный исходный PNG; точный маршрут и кадр находятся рядом в `frame.json`.

```bash
"$py" -Bu deploy.py --arm D --seed 642501 --rgb examples/confirm-00/raw.png \
  --motion physical/confirm-00-turn/physics/trajectory.npz \
  --wire physical/confirm-00-turn/wire.json --center-s 4.15 --output /tmp/go2-deepblind-frame-124.png
```

Заявленные интервалы показывают неопределённость по независимым семействам при трёх фиксированных тренировочных seed. Регулярные измерения робота, диагностические истинные позы и искусственно ухудшенные измерения хранятся и оцениваются раздельно.
