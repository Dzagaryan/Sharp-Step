# SharpStep video restoration prototype

The network receives the current RGB frame, two preceding frames, and three synchronized snapshots of robot telemetry. It predicts the RGB correction toward a sharp global-shutter reference. The temporal input and sensor windows are causal at the time the degraded frame is available.

## Data and comparison

The renderer uses the recorded Go2 camera poses to integrate exposure across time and delay each row according to rolling-shutter readout. The first experiment uses 192 × 108 RGB, 30 FPS, a 20 ms exposure, and a 10 ms readout. The renderer assigns texture phases by simulation seed and environment; the two controllers in a matched pair see the same room texture.

Four seeds are used to train, one to select checkpoints, and one to test. All controllers and frames from each seed stay in the same split. The same architecture is trained with image inputs alone, with IMU, or with IMU, commands, joints, and foot contacts. PSNR and SSIM are computed per frame and averaged over clips.

## Reproduce on the lab workstation

From the workspace root:

```bash
bash projects/SharpStep-sandbox/restoration/run_experiment.sh
```

The script creates a new folder under `projects/SharpStep-sandbox/runs`. It writes paired clips to `dataset`, trained weights and quality scores to `models`, and a paced demonstration to a `stream-full.*` folder.

Replay an existing checkpoint through the decoder, restoration network, and encoder:

```bash
bash projects/SharpStep-sandbox/restoration/run_stream.sh RUN_DIRECTORY 7106-lateral_pi-0 full --pace
```

The recorded input is paced at 30 FPS. The processing latency starts once an RGB frame is read and includes packing inputs, GPU restoration, and returning the output to CPU. The pipeline deadline check compares the scheduled frame arrival with completion of the write of its restored RGB frame. Camera acquisition, physical drivers, and embedded hardware speed require a separate measurement.

## Develop the command-conditioned restoration pipeline

`study_protocol.json` sets the comparison and confirmation criteria.
`benchmark_protocol.json` selects six existing Go2 seeds for development.
For each rollout the paired renderer uses two static scenes and produces blur-only,
rolling-shutter-only, and combined images at the same sharp-reference instant.
Scene depth and visible source coordinates are labels. The scan-motion experiment
uses a fixed 1.5 m depth to build deployment-side warps.

With the repository's sandbox directory on `PYTHONPATH`, run the following from
that directory in the same Python environment as the restoration experiment.
`RUN` is an existing, empty output directory. Use `--smoke` on the renderer for
a short exercise of every scene and seed.

```bash
export PYTHONPATH="$PWD"
python restoration/paired_benchmark.py --recordings runs --output "$RUN/dataset"
python restoration/audit_paired_benchmark.py --dataset "$RUN/dataset" --output "$RUN/audit.json"
OPENBLAS_NUM_THREADS=1 python restoration/scan_motion.py \
  --recordings runs --dataset "$RUN/dataset" --output "$RUN/scan_motion"
```

The scan-motion run compares gyro, learned IMU, learned IMU plus commands, commands
shifted by one second, and a command-motion prior with a learned residual. It fits
each sensor condition and wait policy only on training rollouts, then scores the
remaining development rollouts. It records physical sensor waiting time.

Fit the restored-image methods and run single-frame streaming inference on the
same development data:

```bash
OPENBLAS_NUM_THREADS=1 python restoration/train_hybrid.py \
  --dataset "$RUN/dataset" --recordings runs --motion-library "$RUN/scan_motion" \
  --output "$RUN/hybrid" --steps 600 --batch 10
OPENBLAS_NUM_THREADS=1 python restoration/hybrid_replay.py \
  --dataset "$RUN/dataset" --recordings runs --motion-library "$RUN/scan_motion" \
  --weights "$RUN/hybrid" --output "$RUN/hybrid-latency.json"
```

For the matching guided variant, pass
`--modes guided_image guided_gyro guided_imu guided_imu_command guided_imu_shifted_command guided_command_prior_residual`
to both commands and choose a new output directory. Guided modes retain the raw
sample on the image residual path and give the network the difference between the
geometrically rectified frame and the raw frame as an additional input.

The streaming replay times each frame from decoded host RGB through sensor
feature selection, motion prediction, restoration and delivery of restored host
RGB. Sensor waits and processing queues are evaluated on the recorded clock.
The reported development data and models are inspected during selection. Use
new motion seeds, scene textures and a frozen protocol for confirmation.

Run the joint and contact ablation on the same motion packets with
`OPENBLAS_NUM_THREADS=1 python restoration/state_ablation.py --dataset "$RUN/dataset" --recordings runs --output "$RUN/state-ablation"`.

## Command timing and joint targets

`bash run_exposure_recording.sh LOCAL_IMAGE LABEL REPEATS SEED POLICY SURFACE --timed-maneuvers`
logs independent acceleration, turn and braking onsets and preserves distinct
clock arrays for issue, policy consumption, first joint-target application and
observer availability. `--command-delivery-ms=N` optionally models transport
delay. The raw IMU timestamps remain on the same simulation clock. Validate a
run with `python restoration/audit_command_clock.py --recording RUN_DIRECTORY --output clock-audit.json`.

For records containing joint targets and base-relative foot positions, render
with `--source-prefix exposure-restoration-state- --protocol restoration/state_benchmark_protocol.json`.
Use `fit_control_library.py` in place of `scan_motion.py`, with the same dataset,
recordings and output arguments. The additional guided modes accepted by
`train_hybrid.py`, `evaluate_geometry.py`, and `hybrid_replay.py` compare
joint-target inputs, shifted joint targets, integrated gyro, and stance-foot
kinematics.

`transition_pairs.py` chooses similar donor rollouts using command traces only.
`evaluate_transitions.py` uses the identical image checkpoint and source clips
with timely commands, delayed commands, and a matching stream with a different
onset. `evaluate_restore_oracle.py` measures the benefit available to the same
deblurring checkpoint if camera pose and scene depth are supplied as simulator truth.

## Independent confirmation and local release

The inputs and scoring logic are frozen in the confirmation freeze directory.
Verify its contents with `sha256sum -c SHA256SUMS` from that directory. The
run directory contains the paired frame dataset, controller and dataset audits,
and the full per-frame metrics. Retain the development result from
`evaluate_restore_oracle.py` at `$RUN/oracle-headroom-development.json`.
Once scoring finishes, run the delivered-prefix check and prepare the audited
summary, report, and figures from the sandbox directory:

```bash
PYTHONPATH="$PWD:$PWD/restoration" python restoration/audit_causal_replay.py \
  --dataset "$RUN/dataset" --recordings runs --freeze "$FREEZE" \
  --output "$RUN/causal-replay-audit.json"
python restoration/report_confirmation.py --run "$RUN" --freeze "$FREEZE" \
  --output "$RUN/scientific-summary.json" --report "$RUN/report.txt"
python restoration/plot_confirmation_effects.py --summary "$RUN/scientific-summary.json" \
  --output "$RUN/paired-effects.png"
python restoration/plot_wait_curve.py --latency "$RUN/latency-waits.json" \
  --geometry "$RUN/geometry-waits.json" --title "Go2 independent confirmation" \
  --output "$RUN/wait-curve.png"
python restoration/package_confirmation.py --run "$RUN" --freeze "$FREEZE" \
  --recordings runs --report "$RUN/report.txt" --output "$EXPORT"
```

Use a fresh `EXPORT` directory. The core archive includes the frozen setup,
raw trajectories and derived scores. The three other archives retain every
rendered clip, separated by terrain. Extract all four into a common directory.
