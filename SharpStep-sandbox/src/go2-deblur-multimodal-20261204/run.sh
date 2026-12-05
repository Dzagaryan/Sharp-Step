#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")"
interpreter="${SHARPSTEP_PYTHON:-/home/robotics/dojo-robodojo/miniconda3/envs/robodojo/bin/python}"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2
run() { "$interpreter" -u "$@"; }
case "${1:-example}" in
  example)
    run pipeline.py --model best --route new-07-turn --frame 52 --output examples/best-frame52.png
    ;;
  all)
    run fetch_naf.py
    run acquisition.py run
    run data.py register
    for split in train validation legacy test; do run data.py "$split"; done
    run trajectory.py fit
    run trajectory.py select
    for split in train validation legacy test; do run trajectory.py save "$split"; done
    run ../turn-deblur-author-comparison-20261202/score.py --output-dir legacy-recheck
    run legacy.py
    run author_scores.py legacy
    run author_scores.py validation
    run training.py
    run refine.py
    run audit_inputs.py
    run clearance.py
    run author_scores.py validation --amended
    run archive_compare.py validation
    run freeze.py
    run replay_check.py test
    run author_scores.py test --amended
    run archive_compare.py test
    run score_pipeline.py
    run profile_deploy.py
    run analyze.py
    run publish_table.py
    run geometry_detail.py
    run shared_predictor.py
    run examples.py
    run pipeline.py --model best --route new-07-turn --frame 52 --output examples/best-frame52.png
    run provenance.py
    run make_report.py
    run verify_results.py
    ;;
  verify)
    run verify_results.py
    ;;
  *)
    echo 'Usage: ./run.sh [example|verify|all]' >&2
    exit 2
    ;;
esac
