#!/bin/bash
# Image-capture runs for the review checks C1 and C2. Same environment as run_pw.sh cell(), but world dev_img
# (camera_detect_img = camera_detect_c4 + image saving) and new output folders; nothing in results/train or results/test_* is touched.
#   c1 = replay of SAC training seed 3 (conveyor seed 303, PW_SEED 3) for 50 episodes; frame 0 of every episode,
#        every 5th frame of episodes 46-48 (scene shift after ep 47, reports/train_nominal_gate.md)
#   c2 = seed 61 (dev), no intervention, jerky N 10 (+ ep0): encoder crop of every frame, for the offline ImageNet-normalisation check
# Usage: [DRY=1] bash scripts/run_img.sh c1|c2
set -uo pipefail
P="$(cd "$(dirname "$0")/.." && pwd)"; cd "$P"
stop() { echo "STOP: $*"; exit 1; }
sha256sum -c --quiet sha256_base.txt || stop "sha256 differs from sha256_base.txt"
ANFIS="$P/models/anfis/dev/anfis_kx_k10_x0.124703.pt"
RSSM="$P/models/rssm/rssm_c4.pt"
case "${1:-}" in
  c1) out=results/img/c1_train_s3; eps=50; seed=303; sc=mix
      extra=(PW_MODE=sac PW_TRAIN=1 PW_OUT="$P/$out/sac_s3_replay.pt" PW_SEED=3 CAM45_IMG_EPS=46,47,48 CAM45_IMG_STRIDE=5) ;;
  c2) out=results/img/c2_c_jerky; eps=11; seed=61; sc=jerky
      extra=(PW_RAND=1 CAM45_IMG_EPS=all CAM45_IMG_STRIDE=1 CAM45_IMG_CROP=1) ;;
  *) echo "usage: [DRY=1] $0 c1|c2"; exit 1 ;;
esac
[ -n "${DRY:-}" ] && { echo "out=$out eps=$eps seed=$seed scenario=$sc ${extra[*]}"; exit 0; }
[ ! -e "$out" ] || stop "$out exists (no silent rerun)"
! pgrep -x webots-bin > /dev/null || stop "another Webots is running"
mkdir -p "$out"
rm -f /tmp/cam45_episode.txt /tmp/eval_phase.txt /tmp/cam45_joints.txt /tmp/cam45_transit_alert.txt /tmp/cam45_risk_alpha.txt \
      /tmp/cam45_episode_outcomes.jsonl /tmp/cam45_episode_done.txt /tmp/cam45_episode_abort.json
printf 'run=%s\nseed=%s\neps=%s\nscenario=%s\nworld=dev_img\nextra=%s\n' "$1" "$seed" "$eps" "$sc" "${extra[*]}" > "$out/run_config.txt"
# shortcut: env block copied from run_pw.sh cell() (branch c / onn: no halt rule); keep both in sync if either changes
env -i HOME="$HOME" DISPLAY="${DISPLAY:-}" PATH=/usr/local/bin:/usr/bin:/bin \
  FAULT_SCENARIO="$sc" CAM45_CROP_BOX=109,80,549,520 CAM45_RSSM_CHECKPOINT="$RSSM" CAM45_REALTIME_ALPHA_ANFIS="$ANFIS" \
  CAM45_PRED_ERROR_HIGH=30 CAM45_PRED_ERROR_CRITICAL=45 CAM45_ALPHA_X3_SPIKE_HARD=1.0 \
  CAM45_CONVEYOR_SEED=$seed CAM45_CAN_TRACE=1 \
  CAM45_FAULT_VIBRATION_AMP=0.15 CAM45_FAULT_VIBRATION_FREQ=0.5 CAM45_FAULT_JERKY_ADVANCE=5 CAM45_FAULT_JERKY_HOLD=5 \
  CAM45_FAULT_PAUSE_START=20 CAM45_FAULT_PAUSE_DURATION=30 CAM45_FAULT_SPEED_VEL=0.5 CAM45_FAULT_PREMATURE_STEP=20 \
  CAM45_USE_RESIDUAL_SAC=0 CAM45_BASELINE_FAILSAFE_WHEN_NO_SAC=0 CAM45_BASELINE_FAILSAFE_ALPHA=0.60 \
  CAM45_BASELINE_FAILSAFE_CONSEC=5 CAM45_FAILSAFE_GRACE_STEPS=35 CAM45_FAILSAFE_MIN_TRANSIT_STEP=20 \
  CAM45_SAC_ALPHA_ENTER=0.20 CAM45_SAC_ALPHA_EXIT=0.12 CAM45_SAC_EMERGENCY_STOP=0 CAM45_SAC_EMERGENCY_ALPHA=0.90 \
  CAM45_SAC_EMERGENCY_CONSEC=8 CAM45_TELEPORT_EVAL=0 CAM45_OUTCOME_FILE="$P/$out/outcomes.jsonl" \
  CAM45_NOMINAL_EPISODES=$eps CAM45_JOINT_MAX_VELOCITY=15 CAM45_GRIPPER_OPEN_PLACE_WAIT=12 CAM45_ENABLE_MOTION_LOG=0 \
  CAM45_DATASET_DIR="$P/$out/phase_train" CAM45_IMG_DIR="$P/$out/img" "${extra[@]}" \
  timeout -k 30 $((eps * 60 + 600)) webots --mode=fast --no-rendering --minimize --batch --stdout --stderr \
  "$P/webots/worlds/ur5e_tabletop_dev_img.wbt" > "$out/anomaly_run.log" 2>&1
rc=$?
[ $rc -eq 0 ] || stop "$out: webots rc=$rc"
touch "$out/.done"
echo "DONE $1 $(date +%F_%H:%M)"
