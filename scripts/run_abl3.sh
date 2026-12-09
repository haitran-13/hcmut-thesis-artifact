#!/bin/bash
# Appendix A9.1 runner (preregistration): astar of A9 with policy seeds 1 and 3, copy of run_abl2.sh.
# Machine 1, one Webots at a time; DRY=1 prints the cells and starts nothing.
#   abl3_smoke = seed 61, N 2: astar_s1/jerky, astar_s3/jerky (results/abl3_smoke)
#   abl3       = seed 71, N 40: astar_s1, astar_s3 x nominal, weak, jerky, pause, vibration, speed (12 cells, results/abl3)
# Cell = the astar_s2 cell of run_abl2.sh with policy sac_s<k>.pt (k = 1 | 3), same world dev_abl2, PW_ABL=astar, reports/abl2_calib.json, same env.
# Checks: sha256_base.txt, sha256_policies.txt, sha256_abl2.txt, sha256_abl3.txt; then per cell as run_abl2.sh (.done, no rerun, disk, one Webots,
# timeout, check_cell.py, can gate, [Cam45-ABL] mode=astar and [Cam45-PW] mode=sac lines, every policy ok line = sac_s<k>.pt, no Traceback, no NaN, no nonfinite_joints > 0).
# Usage: [DRY=1] bash scripts/run_abl3.sh abl3_smoke|abl3
set -uo pipefail
P="$(cd "$(dirname "$0")/.." && pwd)"; cd "$P"
PHASE="${1:-}"
case "$PHASE" in abl3_smoke|abl3) ;; *) echo "usage: [DRY=1] $0 abl3_smoke|abl3"; exit 1 ;; esac
stop() { echo "STOP: $*"; exit 1; }
for f in sha256_base.txt sha256_policies.txt sha256_abl2.txt sha256_abl3.txt; do sha256sum -c --quiet "$f" || stop "sha256 differs from $f"; done
ANFIS="$P/models/anfis/dev/anfis_kx_k10_x0.124703.pt"
RSSM="$P/models/rssm/rssm_c4.pt"
CALIB="$P/reports/abl2_calib.json"
NC=0

cell() {  # seed n scenario branch [K=V ...]; branch astar_s1 | astar_s3
  local seed=$1 n=$2 sc=$3 br=$4; shift 4
  local out="results/$PHASE/$br/$sc" eps=$((n + 1)) abl=${br%_s*} k=${br#*_s} w=dev_abl2
  [[ "$br" =~ ^astar_s[13]$ ]] || stop "unknown branch $br"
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
  [ "$(grep '^\[Cam45-PW\] policy ok ' "$out/anomaly_run.log" | sort -u)" = "[Cam45-PW] policy ok $P/results/train/sac_s$k.pt" ] \
    || stop "$out: '[Cam45-PW] policy ok' lines must all load sac_s$k.pt"
  ! grep -qiwE "nan|Traceback" "$out/anomaly_run.log" || stop "$out: Traceback or NaN in log"
  ! grep -qE "^\[Cam45-ABL\] ep=[0-9]+ .*nonfinite_joints=[1-9]" "$out/anomaly_run.log" || stop "$out: NaN/inf joints read"
  printf 'scenario\troot\n%s\t%s\n' "$sc" "$P/$out" > "$out/manifest.tsv"
  python3 scripts/can_trace_check_pw.py --gate "$out/manifest.tsv" > "$out/can_check.jsonl" \
    || { tail -1 "$out/can_check.jsonl"; stop "can gate failed: $out"; }
  touch "$out/.done"
}

case $PHASE in
  abl3_smoke) for b in astar_s1 astar_s3; do cell 61 2 jerky $b PW_RAND=1; done ;;
  abl3) for b in astar_s1 astar_s3; do
         cell 71 40 nominal $b
         for f in weak jerky pause vibration; do cell 71 40 $f $b PW_RAND=1; done
         cell 71 40 speed $b
       done ;;
esac
echo "ALL DONE $PHASE $(date +%F_%H:%M)${DRY:+ DRY cells=$NC}"
