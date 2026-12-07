# Запуск

Команды выполняются из каталога physical-continuous-vo. Минимальный исполняемый контур использует Python, NumPy, SciPy и OpenCV с поддержкой FFmpeg и параметра CAP_PROP_N_THREADS. На этой машине зависимости установлены в jeplo-venv.

~~~sh
P=../../../cache/jeplo-venv/bin/python
C=../../../cache/octosense
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
"$P" replay_stereo.py --left "$C/short/img_left.mp4" --right "$C/short/img_right.mp4" \
    --calibration "$C/calibration-channels/channels.npz" --start 2 --end 5 \
    --method raw --output /tmp/octosense-vo.csv
~~~

Для длинной поездки используются long/img_left.mp4, long/img_right.mp4 и holdout-channels/channels.npz. Проигрывателю нужны только поля left_t, right_t в секундах часов устройства, resolution, left_intrinsics, right_intrinsics, left_dist, right_dist и right_to_left (4×4, перенос в метрах). Порядок компонент позы в CSV — x,y,z и кватернион x,y,z,w. Поза переводит векторы локальной ректифицированной камеры в начальную камеру. Каждая строка обработки обозначает ID двух реальных кадров. При выборе правой пары по устройству выдача возможна только после получения обоих кадров. Крайний правый момент может иметь небольшую положительную разность с левым. Физические часы получения сообщений в архиве отсутствуют. Исходный BGR OpenCV уменьшается до полного 480×364 и одинаково переводится в RGB. Флаг --method clahe добавляет обработку перед ректификацией.

## Полная лабораторная серия

Нужны также HDF5 короткой поездки с каналами ouster и экструзиками, NumPy-файлы калибровки и телеметрии обоих заездов, Torch, Photon и веса [first_blind.pt](../../sharpstep-campaign-20261128/photon-first/first_blind.pt). Номера ядер в командах соответствуют использованному хосту и могут быть заменены разрешёнными у вас. Кэш изображений и траекторий вторично используется при повторном запуске. Выход figure_vo.py использует уже рассчитанные коэффициенты колёсной диагностики. В ветви с гироскопом исправлена компоновка буфера OpenCV. [Разница и её назначение](BUFFER-REPAIR.md)

~~~sh
for bounds in "short 2 30" "short 31 111" "long 404 524"; do
    "$P" io_vo.py $bounds 12 13
    "$P" photometric.py $bounds 12 13 14 15 16 17
done
"$P" run_vo.py dev short 2 30 --methods raw --cores 12 13 14 15
"$P" run_vo.py dev-gyro short 2 30 --methods raw --hz 20 --refresh 0.2 --gyro 1
"$P" run_vo.py test short 31 111 --methods raw clahe photon first_blind --hz 20 --refresh 0.2 --gyro 0
"$P" run_vo.py test short 31 111 --methods raw first_blind --hz 20 --refresh 0.2 --gyro 1
"$P" run_vo.py test long 404 524 --methods raw clahe photon first_blind --hz 20 --refresh 0.2 --gyro 0
"$P" analyze_vo.py
"$P" checks_vo.py
"$P" audit_scope.py
"$P" gyro_factor.py
"$P" vendor_diagnostic.py
"$P" wheel/evaluate_wheels.py
"$P" wheel/encoders_only.py
"$P" bias_sensitivity.py
"$P" figure_vo.py
"$P" wheel/figure.py
"$P" verify_final.py
~~~

Артефакты каждого метода в test/*.npz включают реальное время, ID, накопленные SE(3), допуск решения и диагностические измерения. Вышедшая траектория сохраняется даже при отказе. В wheel/output-paths.npz хранятся пути и каузальные маски расхождения и стоянки. Файлы results.json и wheel/results.json содержат основные и дополнительные сравнения с одними и теми же LIO-отсчётами. Для контроля без единого операционного чтения IMU отдельный wheel/encoders-path.npz и wheel/encoders-only.json. Таблица времени локального хоста чувствительна к совместной нагрузке и повторно измеряется checks_vo.py.
