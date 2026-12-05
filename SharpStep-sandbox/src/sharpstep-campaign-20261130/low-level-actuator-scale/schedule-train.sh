set -eu
py=../../../cache/jeplo-venv/bin/python
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
while [ ! -f bank/old36.npz ] || ! rg -q '691' bank-old36.log;do sleep 2;done
for size in 18 54;do
    taskset -c 9 "$py" -Bu fit.py "$size" > "train-$size.log" 2>&1
done
while [ ! -f train/repeat/train-001-policy/done ] || [ "$(find train/captures -name done | wc -l)" -ne 240 ];do sleep 3;done
taskset -c 9 "$py" -Bu bank.py train > bank-train.log 2>&1
for size in 100 174;do
    taskset -c 9 "$py" -Bu fit.py "$size" > "train-$size.log" 2>&1
done
