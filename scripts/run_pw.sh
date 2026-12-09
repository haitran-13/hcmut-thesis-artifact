#!/bin/bash
# Proposal-weak runner (preregistration sections 4-10). Machine 1, one Webots at a time.
# DRY=1 prints the cells and starts nothing.
#   f0      = reproduction: new controller vs rerun controller, 5 episodes (unseeded; seed 11), weak s = 1.0
#   f1      = seed 11, 10 episodes: weak s = 0.5, 0.3, 0.15 x c, off, gm, oldsac, oracle; nominal c
#   f1b     = appendix A2, seed 11, 20 episodes: jerky (HOLD 5), pause (DURATION 30) x c, off, gm, oracle6
#   f1c     = appendix A3, seed 12: jerky (HOLD 5) N 20, pause (DURATION 30) N 40 x c, off, gm, gq
#   f2      = appendix A4, seed 13: nominal N 20, jerky (HOLD 5) N 20, pause (DURATION 30) N 40, speed (0.5) N 20 x c, off, off90, gq90
#   train   = SAC seed k on conveyor seed 300 + k, k = 1..3, 600 episodes, mix, no stop rule (onn)
#   dev     = appendix A6, seed 61, 20 episodes: nominal + 4 faults (drawn parameters) + speed (0.5) x c, off, off90, gq90, on_s1..3
#   test_b  = appendix A6, seed 71, 40 episodes: same 6 faults x same 7 branches
#   test_a  = appendix A6, rerun test world, no scene seed, fixed levels: 5 faults (speed 0.5) N 40, nominal N 80 x c, off, on_s1..3
# Every phase first checks sha256_base.txt (dev, test: also sha256_policies.txt) and stops on any difference.
# Evaluation cells run N + 1 episodes (ep0 = warm-up, as the rerun). Seeded cells on the new world pass the can gate.
# Usage: [DRY=1] bash scripts/run_pw.sh f0|f1|f1b|f1c|f2|train|dev|test_b|test_a
set -uo pipefail
P="$(cd "$(dirname "$0")/.." && pwd)"; cd "$P"
PHASE="${1:-}"
case "$PHASE" in f0|f1|f1b|f1c|f2|train|dev|test_b|test_a) ;; *) echo "usage: [DRY=1] $0 f0|f1|f1b|f1c|f2|train|dev|test_b|test_a"; exit 1 ;; esac
stop() { echo "STOP: $*"; exit 1; }
SHA_FILE="${SHA_FILE:-$P/sha256_base.txt}"
sha256sum -c --quiet "$SHA_FILE" || stop "sha256 differs from $SHA_FILE"
if [ -z "${DRY:-}" ] && [[ "$PHASE" =~ ^(dev|test_b|test_a)$ ]]; then
  [ -f sha256_policies.txt ] || stop "sha256_policies.txt missing (train first)"
  sha256sum -c --quiet sha256_policies.txt || stop "policy sha256 differs"
fi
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

case $PHASE in
  f0) cell ref_noseed "" 5 nominal ref
      cell new_noseed "" 5 nominal c
      cell ref_s11 11 5 nominal ref
      cell new_s11 11 5 nominal c
      cell weak1_s11 11 5 weak c CAM45_FAULT_WEAK_GAIN=1.0 ;;
  f1) cell c_nominal 11 10 nominal c
      for s in 0.5 0.3 0.15; do
        for b in c off gm oldsac oracle; do cell "${b}_s$s" 11 10 weak $b CAM45_FAULT_WEAK_GAIN=$s; done
      done ;;
  f1b) for f in jerky pause; do
         for b in c off gm oracle6; do cell "${f}_${b}" 11 20 $f $b; done
       done ;;
  f1c) for fn in jerky:20 pause:40; do
         f=${fn%:*} n=${fn#*:}
         for b in c off gm gq; do cell "${f}_${b}" 12 $n $f $b; done
       done ;;
  f2) for fn in nominal:20 jerky:20 pause:40 speed:20; do
        f=${fn%:*} n=${fn#*:}
        for b in c off off90 gq90; do cell "${f}_${b}" 13 $n $f $b; done
      done ;;
  train) for k in 1 2 3; do
           [ -n "${DRY:-}" ] || [ ! -f "results/train/sac_s$k.pt" ] || [ -e "results/train/s$k/.done" ] || stop "results/train/sac_s$k.pt exists"
           cell "s$k" $((300 + k)) 600 mix "onn_s$k"
           [ -n "${DRY:-}" ] || python3 -c "
import sys, torch
ck = torch.load(sys.argv[1], map_location='cpu', weights_only=False); n = sum(1 for _ in open(sys.argv[1][:-3] + '.log.jsonl'))
sys.exit(0 if ck['pw_run']['episodes_done'] == n and n >= 595 else 1)" "results/train/sac_s$k.pt" || stop "checkpoint s$k: episodes_done != log lines or < 595"
         done
         [ -n "${DRY:-}" ] || sha256sum results/train/sac_s[123].pt > sha256_policies.txt ;;
  dev) for b in c off off90 gq90 on_s1 on_s2 on_s3; do faults_rand 61 20 $b; done ;;
  test_b) for b in c off off90 gq90 on_s1 on_s2 on_s3; do faults_rand 71 40 $b; done ;;
  test_a) for b in c off on_s1 on_s2 on_s3; do
            cell "$b/nominal" "" 80 nominal $b
            cell "$b/weak" "" 40 weak $b CAM45_FAULT_WEAK_GAIN=0.3
            cell "$b/jerky" "" 40 jerky $b CAM45_FAULT_JERKY_HOLD=5
            cell "$b/pause" "" 40 pause $b CAM45_FAULT_PAUSE_DURATION=30
            cell "$b/vibration" "" 40 vibration $b CAM45_FAULT_VIBRATION_AMP=0.15
            cell "$b/speed" "" 40 speed $b CAM45_FAULT_SPEED_VEL=0.5
          done ;;
esac
echo "ALL DONE $PHASE $(date +%F_%H:%M)${DRY:+ DRY cells=$NC}"
