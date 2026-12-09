#!/bin/bash
# C5 runner (preregistration, appendix A10): block B of run_pw.sh (test_b) repeated on scene seed 81, copy of run_pw.sh.
# Machine 1, one Webots at a time; DRY=1 prints the cells and starts nothing.
#   test_c = seed 81, 40 episodes (+ ep0): nominal + 4 faults (drawn parameters) + speed (0.5) x c, off, off90, gq90, on_s1..3 (results/test_c)
# Checks: sha256_base.txt, sha256_policies.txt, sha256_c5.txt, 5 GB free, results/test_c not another block's folder; then per cell as run_pw.sh (.done, no rerun, disk, one Webots, timeout,
# check_cell.py, can gate).
# Usage: [DRY=1] bash scripts/run_c5.sh test_c
set -uo pipefail
P="$(cd "$(dirname "$0")/.." && pwd)"; cd "$P"
PHASE="${1:-}"
[ "$PHASE" = test_c ] || { echo "usage: [DRY=1] $0 test_c"; exit 1; }
stop() { echo "STOP: $*"; exit 1; }
for f in sha256_base.txt sha256_policies.txt sha256_c5.txt; do sha256sum -c --quiet "$f" || stop "sha256 differs from $f"; done
[ "$(df -BG --output=avail "$P" | tail -1 | tr -dc 0-9)" -ge 5 ] || stop "disk < 5 GB"
R="$(realpath -m "results/$PHASE")"
[ "$R" = "$(realpath results)/$PHASE" ] || stop "results/$PHASE resolves to $R"
for d in results/*/; do [ "$(realpath "$d")" != "$R" ] || [ "${d%/}" = "results/$PHASE" ] || stop "results/$PHASE is the same directory as $d"; done
ANFIS="$P/models/anfis/dev/anfis_kx_k10_x0.124703.pt"
RSSM="$P/models/rssm/rssm_c4.pt"
NC=0

cell() {  # name seed("" = none) n scenario branch [K=V ...]
  local name=$1 seed=$2 n=$3 sc=$4 br=$5; shift 5
  local out="results/$PHASE/$name" eps=$((n + 1)) residual=0 fs=0 fsa=0.60 fsc=5 emg=0 emga=0.90 emgc=8 mode_line="[Cam45-PW] mode=" w
  local -a pw=()
  [ "$PHASE" = train ] && eps=$n
  case $br in
    ref|c) mode_line=- ;;
    off) fs=1; mode_line=- ;;
    off90) fs=1; fsa=0.90; fsc=8; mode_line=- ;;
    gq90) fs=1; fsa=0.90; fsc=8; pw=(PW_MODE=gq) ;;
    gm|gq|oracle|oracle6) fs=1; pw=(PW_MODE=$br) ;;
    oldsac) residual=1; emg=1; emga=0.60; emgc=5; mode_line="residual SAC loaded" ;;
    onm_s[123]) fs=1; pw=(PW_MODE=sac PW_POLICY="$P/results/train/sac_${br#onm_}.pt") ;;
    on_s[123]) fs=1; fsa=0.90; fsc=8; pw=(PW_MODE=sac PW_POLICY="$P/results/train/sac_${br#on_}.pt") ;;
    onn_s[123]) pw=(PW_MODE=sac PW_TRAIN=1 PW_OUT="$P/results/train/sac_${br#onn_}.pt" PW_SEED="${br#onn_s}") ;;
    *) stop "unknown branch $br" ;;
  esac
  [ "$*" != "${*/PW_RAND=1/}" ] && [ "$mode_line" = - ] && mode_line="[Cam45-PW] mode="
  if [ "$br" = ref ]; then w=$([ -n "$seed" ] && echo dev_c4 || echo eval_c4); else w=$([ -n "$seed" ] && echo dev_pw || echo eval_pw); fi
  NC=$((NC + 1))
  if [ -n "${DRY:-}" ]; then
    echo "cell=$PHASE/$name branch=$br seed=${seed:-none} N=$n episodes=$eps scenario=$sc world=$w $*"
    return 0
  fi
  [ -e "$out/.done" ] && return 0
  [ ! -e "$out" ] || stop "$out exists without .done (no silent rerun)"
  [ "$(df -BG --output=avail "$P" | tail -1 | tr -dc 0-9)" -ge 5 ] || stop "disk"
  ! pgrep -x webots-bin > /dev/null || stop "another Webots is running"
  mkdir -p "$out" results/train
  rm -f /tmp/cam45_episode.txt /tmp/eval_phase.txt /tmp/cam45_joints.txt /tmp/cam45_transit_alert.txt /tmp/cam45_risk_alpha.txt \
        /tmp/cam45_episode_outcomes.jsonl /tmp/cam45_episode_done.txt /tmp/cam45_episode_abort.json
  printf 'branch=%s\nseed=%s\nn=%s\nscenario=%s\nworld=%s\nextra=%s\n' "$br" "$seed" "$n" "$sc" "$w" "$*" > "$out/run_config.txt"
  env -i HOME="$HOME" DISPLAY="${DISPLAY:-}" PATH=/usr/local/bin:/usr/bin:/bin \
    FAULT_SCENARIO="$sc" CAM45_CROP_BOX=109,80,549,520 CAM45_RSSM_CHECKPOINT="$RSSM" CAM45_REALTIME_ALPHA_ANFIS="$ANFIS" \
    CAM45_PRED_ERROR_HIGH=30 CAM45_PRED_ERROR_CRITICAL=45 CAM45_ALPHA_X3_SPIKE_HARD=1.0 \
    ${seed:+CAM45_CONVEYOR_SEED=$seed} CAM45_CAN_TRACE=1 \
    CAM45_FAULT_VIBRATION_AMP=0.15 CAM45_FAULT_VIBRATION_FREQ=0.5 CAM45_FAULT_JERKY_ADVANCE=5 CAM45_FAULT_JERKY_HOLD=5 \
    CAM45_FAULT_PAUSE_START=20 CAM45_FAULT_PAUSE_DURATION=30 CAM45_FAULT_SPEED_VEL=0.5 CAM45_FAULT_PREMATURE_STEP=20 \
    CAM45_USE_RESIDUAL_SAC=$residual CAM45_BASELINE_FAILSAFE_WHEN_NO_SAC=$fs CAM45_BASELINE_FAILSAFE_ALPHA=$fsa \
    CAM45_BASELINE_FAILSAFE_CONSEC=$fsc CAM45_FAILSAFE_GRACE_STEPS=35 CAM45_FAILSAFE_MIN_TRANSIT_STEP=20 \
    CAM45_SAC_ALPHA_ENTER=0.20 CAM45_SAC_ALPHA_EXIT=0.12 CAM45_SAC_EMERGENCY_STOP=$emg CAM45_SAC_EMERGENCY_ALPHA=$emga \
    CAM45_SAC_EMERGENCY_CONSEC=$emgc CAM45_TELEPORT_EVAL=0 CAM45_OUTCOME_FILE="$P/$out/outcomes.jsonl" \
    CAM45_NOMINAL_EPISODES=$eps CAM45_JOINT_MAX_VELOCITY=15 CAM45_GRIPPER_OPEN_PLACE_WAIT=12 CAM45_ENABLE_MOTION_LOG=0 \
    CAM45_DATASET_DIR="$P/$out/phase_train" "${pw[@]}" "$@" \
    timeout -k 30 $((eps * 60 + 600)) webots --mode=fast --no-rendering --minimize --batch --stdout --stderr \
    "$P/webots/worlds/ur5e_tabletop_$w.wbt" > "$out/anomaly_run.log" 2>&1
  local rc=$?
  [ $rc -eq 0 ] || stop "$out: webots rc=$rc"
  python3 scripts/check_cell.py "$out" "$eps" "$mode_line" $([ "$sc" = weak ] && echo weak) || stop "check failed: $out"
  if [ -n "$seed" ] && [ "$br" != ref ]; then
    printf 'scenario\troot\n%s\t%s\n' "$sc" "$P/$out" > "$out/manifest.tsv"
    python3 scripts/can_trace_check_pw.py --gate "$out/manifest.tsv" > "$out/can_check.jsonl" \
      || { tail -1 "$out/can_check.jsonl"; stop "can gate failed: $out"; }
  fi
  touch "$out/.done"
}

faults_rand() {  # seed n branch
  cell "$3/nominal" "$1" "$2" nominal "$3"
  local f; for f in weak jerky pause vibration; do cell "$3/$f" "$1" "$2" $f "$3" PW_RAND=1; done
  cell "$3/speed" "$1" "$2" speed "$3"
}

for b in c off off90 gq90 on_s1 on_s2 on_s3; do faults_rand 81 40 $b; done
echo "ALL DONE $PHASE $(date +%F_%H:%M)${DRY:+ DRY cells=$NC}"
