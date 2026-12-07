# Воспроизведение

Для команд ниже перейти в raw-history-registration. В окружении проекта доступны Python, OpenCV, PyTorch, SciPy, NumPy и модуль компилированного RAW-инверсного оператора предшествующего опыта. Родительский RUN.md объясняет пересборку нативной библиотеки. Первая часть повторно использует снимки прошлых экспериментов.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
PY=../../../cache/jeplo-venv/bin/python
"$PY" check_mapping.py
"$PY" work.py dev
"$PY" analysis_reg.py choose
"$PY" analysis_reg.py dev
"$PY" work.py val
"$PY" analysis_reg.py val
"$PY" geometry_audit.py val-depth
"$PY" geometry_audit.py decompose45
"$PY" summarize_oracles.py
```

Исходные сырые изображения и нативные состояния новых 30 уже сохранены. Повторный запуск пропускает готовые файлы. Сборка Isaac нужна только для генерации новых нативных журналов в пустом каталоге. Процессы работают с симулятором без подключения к аппарату.

```bash
"$PY" confirm/register.py
"$PY" confirm/acquire.py
"$PY" confirm/render_frames.py static 1 3 5
"$PY" confirm/render_frames.py panels 1 3 5
"$PY" confirm/evaluate_registered.py static 1 3 5
"$PY" confirm/evaluate_registered.py panels 1 3 5
"$PY" confirmation.py
"$PY" bench_reg.py 7
"$PY" audit_final.py
"$PY" fig_history.py
"$PY" publish_history.py
"$PY" field-pilot/inventory.py
"$PY" field-pilot/check_preflight.py
```

Устройство рабочего входа определено в operating.py. Оно принимает один фронтальный RGGB12 и перечень EXPOSED каналов, включая реальные моменты поступления. Направление координат — x вперёд в камере, y влево, z вверх, u вправо и v вниз на изображении. Значение глубины — оптическая x-компонента в метрах. Оно не является длиной луча. Для источника k карта k→j говорит, откуда в RGB целевого центра j брать значение на каждом пикселе центра k. Физический цвет фотосайта задаётся фазой RGGB по индексу исходной сетки. Первые один/два кадра используют доступную короткую историю; при отсутствии наблюдаемой глубины применяется 4 м. Все сборки используют одну и ту же исходную компактную CFA-сеть; в геометрии нет дополнительно обучаемого нейросетевого блока. Сцена и истинные точки не входят в параметры рабочего входа. Для времени отдельный одинарный Stream в runtime_reg.py обрабатывает один фактически распакованный пакет за вызов.

Артефакты подготовки натуры находятся в field-pilot. Текст протокола, скрипты, записи/результаты по каждым сцене и окну и журнал исходных нативных seed хранятся вместе.
