# Запуск

Выполнять из этой папки в исходном дереве SharpStep-sandbox. Данные и калибровка читаются из существующих кэшей Go2-W и старых зарегистрированных ветвей. Нужны Linux, системные FFmpeg 6.1 (libavcodec и libavformat major 60, libavutil major 58), ffprobe, проектный CPython с NumPy/SciPy/OpenCV. Используйте обычный Python с включёнными assert. Код декодера проверяет major ABI перед чтением префиксов AVPacket/AVFrame. Реальные полные видеозаписи хранятся в cache/octosense/long/img_left.mp4 и img_right.mp4. Сводные файлы в этой папке имеют ссылки на сырые временные ряды и декодированные ID.

```bash
export MPLCONFIGDIR=/tmp OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 OPENCV_LOG_LEVEL=ERROR
py=../../../cache/jeplo-venv/bin/python
run_lanes() {
    script=$1
    shift
    for lane in 0 1 2; do
        taskset -c $((24+2*lane)),$((25+2*lane)) "$py" "$script" "$@" "$lane" 3 &
    done
    wait
}
"$py" inspect_stream.py
"$py" design_codec.py
for lane in 0 1 2; do
    taskset -c $((24+2*lane)),$((25+2*lane)) "$py" profile_codec.py "$lane" &
done
wait
"$py" freeze_codec.py
run_lanes check_roi.py dev
taskset -c 24,25 "$py" measure_codec.py dev 3 6
run_lanes measure_codec.py new
run_lanes check_roi.py new
"$py" dense_replay.py index
run_lanes dense_replay.py
run_lanes wire_interface.py
run_lanes adaptive_replay.py dev
run_lanes adaptive_replay.py new
"$py" reserve_extra.py
run_lanes confirm_adaptive.py
run_lanes contract_bytes.py
run_lanes final_checks.py
"$py" summarize_codec.py
"$py" final_checks.py
"$py" source_contract.py
"$py" figure.py
```

Первая серия, абляции, условный выход Y8 и дополнительная проверка не должны одновременно использовать одну и ту же пару ядер. Команды запускают по одной проверке на каждую непересекающуюся пару. Для нового локального измерения используйте отдельную копию экспериментальной папки без results/roi/png/profiles. Сохранённые пооконные результаты намеренно не перезаписываются. Дополнительная проверка по своему заранее установленному условию открывается после первых 24 результатов и реального успеха adaptive на них. profile_codec.py записывает результаты каждой запущенной очереди в profiles. Скорость зависит от хоста и сборки даже при одном и том же ID фильма.

Запись каждого варианта хранит все входные PTS/ID (PTS = ID×128), корреспонденцию выбранных кадров, реально предъявленные и декодированные байты, байты сохранённой правой очереди, временные ряды покадровой и конечной доставки, геометрический выбор и ответ. Отсутствие корреспонденции входит в итог как отказ с нулевым вращением. Результаты разработческих BGR/Y профилей подсчитывают CPU этапов без затрат хеширования. При количественном актуальном replay CRC готового малого Y входит в стоимость.

Исходный native путь находится в codec.py, packet_source.py, measure_codec.py; вариант раннего сигнала к сжатой правой камере — adaptive_replay.py. Источник байтового сенсорного контракта, ресивер и локальный sink в wire_interface.py; отдельный упаковщик и стоимость lossless PNG в contract_bytes.py. Живая поза использует только фронтенд и текущий поток наблюдений. Интегрированная IMU используется оценщиком отдельно. Ни один скрипт не посылает команды роботу.
