#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")"
export PYTHONPATH=../..
bash run.sh
taskset -c 28,29 /home/robotics/dojo-robodojo/miniconda3/envs/robodojo/bin/python -B summarize.py
