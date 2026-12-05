#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
py=/home/robotics/dojo-robodojo/miniconda3/envs/robodojo/bin/python
sha256sum --quiet -c registration.sha256
sha256sum --quiet -c implementation.sha256
sha256sum --quiet -c dependencies.sha256
# Архивные данные дают тот же вывод при отдельном каталоге результатов.
"$py" -B recount.py reproduced 26,28,30
"$py" -B report.py reproduced reproduced.json
cmp results.json reproduced.json
"$py" -B mechanism.py reproduced-mechanism.json
cmp mechanism.json reproduced-mechanism.json
# Для чистого нового сбора сделайте отдельную копию пакета без cases и выходных
# файлов на том же уровне runs, сохраните зависимости и выполните launch.py assignments.
# Новые хостовые часы и замкнутая траектория могут отличаться от записи.
