#!/bin/bash
# Appendix A8 runner (preregistration): ablation without Module 2 (noM2) and without Module 3 (noM3).
# Machine 1, one Webots at a time; DRY=1 prints the cells and starts nothing.
#   abl_smoke = seed 61, N 2: noM2_s1/jerky, noM3_s1/jerky (results/abl_smoke)
#   abl       = seed 71, N 40: noM2_s1..3, noM3_s1..3 x nominal, weak, jerky, pause, vibration, speed (36 cells, results/abl)
# Cell = the on_s* cell of run_pw.sh (SAC sac_s<k>.pt, stop rule 0.90x8, gate 0.20/0.12, grace 35, same env) on world dev_abl, whose only
# change is the camera controller camera_detect_abl (PW_ABL = noM2 | noM3, constants reports/abl_calib.json).
# Checks: sha256_base.txt, sha256_policies.txt, sha256_abl.txt; then per cell as run_pw.sh (.done, no rerun, disk, one Webots, timeout,
# check_cell.py, can gate) plus the [Cam45-ABL] mode=<mode> and [Cam45-PW] mode=sac lines, no Traceback, no NaN in the log.
# Usage: [DRY=1] bash scripts/run_abl.sh abl_smoke|abl
set -uo pipefail
P="$(cd "$(dirname "$0")/.." && pwd)"; cd "$P"
PHASE="${1:-}"
case "$PHASE" in abl_smoke|abl) ;; *) echo "usage: [DRY=1] $0 abl_smoke|abl"; exit 1 ;; esac
stop() { echo "STOP: $*"; exit 1; }
for f in sha256_base.txt sha256_policies.txt sha256_abl.txt; do sha256sum -c --quiet "$f" || stop "sha256 differs from $f"; done
ANFIS="$P/models/anfis/dev/anfis_kx_k10_x0.124703.pt"
RSSM="$P/models/rssm/rssm_c4.pt"
CALIB="$P/reports/abl_calib.json"
NC=0

cell() {  # seed n scenario branch [K=V ...]; branch noM2_s<k> | noM3_s<k>
  local seed=$1 n=$2 sc=$3 br=$4; shift 4
  local out="results/$PHASE/$br/$sc" eps=$((n + 1)) abl=${br%_s*} k=${br#*_s} w=dev_abl
  [[ "$br" =~ ^noM[23]_s[123]$ ]] || stop "unknown branch $br"
  NC=$((NC + 1))
  if [ -n "${DRY:-}" ]; then
    echo "cell=$PHASE/$br/$sc branch=$br abl=$abl policy=sac_s$k seed=$seed N=$n episodes=$eps scenario=$sc world=$w $*"
    return 0
  fi
  [ -e "$out/.done" ] && return 0
  [ ! -e "$out" ] || stop "$out exists without .done (no silent rerun)"
  [ "$(df -BG --output=avail "$P" | tail -1 | tr -dc 0-9)" -ge 5 ] || stop "disk"
  ! pgrep -x webots-bin > /dev/null || stop "another Webots is running"
  mkdir -p "$out"
  rm -f /tmp/cam45_episode.txt /tmp/eval_phase.txt /tmp/cam45_joints.txt /tmp/cam45_transit_alert.txt /tmp/cam45_risk_alpha.txt \
        /tmp/cam45_episode_outcomes.jsonl /tmp/cam45_episode_done.txt /tmp/cam45_episode_abort.json
  printf 'branch=%s\nseed=%s\nn=%s\nscenario=%s\nworld=%s\nextra=%s\n' "$br" "$seed" "$n" "$sc" "$w" "$*" > "$out/run_config.txt"
  env -i HOME="$HOME" DISPLAY="${DISPLAY:-}" PATH=/usr/local/bin:/usr/bin:/bin \
    FAULT_SCENARIO="$sc" CAM45_CROP_BOX=109,80,549,520 CAM45_RSSM_CHECKPOINT="$RSSM" CAM45_REALTIME_ALPHA_ANFIS="$ANFIS" \
    CAM45_PRED_ERROR_HIGH=30 CAM45_PRED_ERROR_CRITICAL=45 CAM45_ALPHA_X3_SPIKE_HARD=1.0 \
    CAM45_CONVEYOR_SEED=$seed CAM45_CAN_TRACE=1 \
    CAM45_FAULT_VIBRATION_AMP=0.15 CAM45_FAULT_VIBRATION_FREQ=0.5 CAM45_FAULT_JERKY_ADVANCE=5 CAM45_FAULT_JERKY_HOLD=5 \
    CAM45_FAULT_PAUSE_START=20 CAM45_FAULT_PAUSE_DURATION=30 CAM45_FAULT_SPEED_VEL=0.5 CAM45_FAULT_PREMATURE_STEP=20 \
    CAM45_USE_RESIDUAL_SAC=0 CAM45_BASELINE_FAILSAFE_WHEN_NO_SAC=1 CAM45_BASELINE_FAILSAFE_ALPHA=0.90 \
    CAM45_BASELINE_FAILSAFE_CONSEC=8 CAM45_FAILSAFE_GRACE_STEPS=35 CAM45_FAILSAFE_MIN_TRANSIT_STEP=20 \
    CAM45_SAC_ALPHA_ENTER=0.20 CAM45_SAC_ALPHA_EXIT=0.12 CAM45_SAC_EMERGENCY_STOP=0 CAM45_SAC_EMERGENCY_ALPHA=0.90 \
    CAM45_SAC_EMERGENCY_CONSEC=8 CAM45_TELEPORT_EVAL=0 CAM45_OUTCOME_FILE="$P/$out/outcomes.jsonl" \
    CAM45_NOMINAL_EPISODES=$eps CAM45_JOINT_MAX_VELOCITY=15 CAM45_GRIPPER_OPEN_PLACE_WAIT=12 CAM45_ENABLE_MOTION_LOG=0 \
    CAM45_DATASET_DIR="$P/$out/phase_train" PW_MODE=sac PW_POLICY="$P/results/train/sac_s$k.pt" PW_ABL="$abl" PW_ABL_CALIB="$CALIB" "$@" \
    timeout -k 30 $((eps * 60 + 600)) webots --mode=fast --no-rendering --minimize --batch --stdout --stderr \
    "$P/webots/worlds/ur5e_tabletop_$w.wbt" > "$out/anomaly_run.log" 2>&1
  local rc=$?
  [ $rc -eq 0 ] || stop "$out: webots rc=$rc"
  python3 scripts/check_cell.py "$out" "$eps" "[Cam45-PW] mode=sac train=0" $([ "$sc" = weak ] && echo weak) || stop "check failed: $out"
  grep -q "^\[Cam45-ABL\] mode=$abl calib_sha=" "$out/anomaly_run.log" || stop "$out: [Cam45-ABL] mode=$abl line missing"
  ! grep -qiwE "nan|Traceback" "$out/anomaly_run.log" || stop "$out: Traceback or NaN in log"
  printf 'scenario\troot\n%s\t%s\n' "$sc" "$P/$out" > "$out/manifest.tsv"
  python3 scripts/can_trace_check_pw.py --gate "$out/manifest.tsv" > "$out/can_check.jsonl" \
    || { tail -1 "$out/can_check.jsonl"; stop "can gate failed: $out"; }
  touch "$out/.done"
}

case $PHASE in
  abl_smoke) for b in noM2_s1 noM3_s1; do cell 61 2 jerky $b PW_RAND=1; done ;;
  abl) for b in noM2_s1 noM2_s2 noM2_s3 noM3_s1 noM3_s2 noM3_s3; do
         cell 71 40 nominal $b
         for f in weak jerky pause vibration; do cell 71 40 $f $b PW_RAND=1; done
         cell 71 40 speed $b
       done ;;
esac
echo "ALL DONE $PHASE $(date +%F_%H:%M)${DRY:+ DRY cells=$NC}"
