#!/usr/bin/env bash
# Rescore every phase from the shipped episode logs and compare each output with the committed reports/ file.
# Usage: bash scripts/reproduce.sh        (PY=/path/to/python3 to choose the interpreter)
# Exit 0 only when every command exits 0 (one named exception: score_f.py f1), every selftest passes and every output matches.
set -u
cd "$(dirname "$0")/.."
PY=${PY:-python3}
export PYTHONDONTWRITEBYTECODE=1

if [ ! -d results/test_b ]; then
  for t in data/results_*.tar.zst data/emb_frame0.tar.zst; do echo "extract $t"; tar --zstd -xf "$t" || exit 1; done
fi

REF=$(mktemp -d)
cp -r reports "$REF/"
FAIL=0
SOFT=""; SELF=""; DIFF=""
mv reports/*_abl2.md reports/*_abl3.md reports/*_test_c.md "$REF/" 2>/dev/null  # dated reports of an earlier run block a rescore on the same day
run() {
  local log="$REF/log_$(echo "$*" | tr ' /' '__').txt" rc
  echo "### $*"; "$PY" "$@" > "$log" 2>&1; rc=$?; echo "exit $rc (log $log)"
  [ $rc = 0 ] && return
  if [ "$*" = "scripts/score_f.py f1" ] && [ $rc = 1 ]; then echo "EXPECTED FAIL: pilot F1 (run before training, not used in the thesis results) does not pass"; return; fi
  FAIL=1
  case "$*" in *selftest*|scripts/test_pw.py|*abl_core.py) SELF="$SELF; $*" ;; *) SOFT="$SOFT; $* (exit $rc)" ;; esac
}
cmp_json() { "$PY" scripts/compare_json.py "$1" "$2" || { FAIL=1; DIFF="$DIFF; $1"; }; }

rm -f results/*.json
for ph in f0 f1 f1b f1c f2 dev test_b test_a; do run scripts/score_f.py $ph; cmp_json results/$ph.json "$REF/reports/$ph.json"; done
run scripts/score_abl.py; cmp_json results/abl.json "$REF/reports/abl.json"

OUT="abl2 abl3 throughput_test_b throughput_test_a paired review_checks train_nominal_gate train_nominal_gate_cause c1_scene run_tables anfis_rules \
     test_c paired_test_c throughput_test_c thesis_numbers_test_c thesis_numbers"
for f in $OUT; do rm -f reports/$f.json; done
run scripts/score_abl2.py; cmp_json reports/abl2.json "$REF/reports/abl2.json"
run scripts/score_abl3.py; cmp_json reports/abl3.json "$REF/reports/abl3.json"
run scripts/throughput.py test_b; cmp_json reports/throughput_test_b.json "$REF/reports/throughput_test_b.json"
run scripts/throughput.py test_a; cmp_json reports/throughput_test_a.json "$REF/reports/throughput_test_a.json"
for s in paired review_checks train_nominal_gate train_nominal_gate_cause c1_scene run_tables; do run scripts/$s.py; cmp_json reports/$s.json "$REF/reports/$s.json"; done
run scripts/anfis_rules.py models/anfis/dev/anfis_kx_k10_x0.124703.pt; cmp_json reports/anfis_rules.json "$REF/reports/anfis_rules.json"
run scripts/thesis_numbers.py; cmp_json reports/thesis_numbers.json "$REF/reports/thesis_numbers.json"
run scripts/score_c5.py
for f in test_c paired_test_c throughput_test_c thesis_numbers_test_c; do cmp_json reports/$f.json "$REF/reports/$f.json"; done
run scripts/thesis_figures.py

for t in "scripts/score_f.py selftest" "scripts/score_abl.py selftest" "scripts/score_abl2.py selftest" "scripts/score_abl3.py selftest" \
         "scripts/thesis_numbers.py selftest" "scripts/thesis_figures.py selftest" "scripts/run_tables.py selftest" "scripts/test_pw.py" "webots/controllers/camera_detect_abl/abl_core.py"; do
  run $t
done
echo "reference copy of reports/: $REF"
[ -n "$SOFT" ] && echo "SOFTWARE ERROR (exit not 0):${SOFT#;}"
[ -n "$SELF" ] && echo "FAILED SELFTEST:${SELF#;}"
[ -n "$DIFF" ] && echo "OUTPUT MISMATCH:${DIFF#;}"
[ $FAIL = 0 ] && echo "ALL OUTPUTS MATCH (except the fields listed in README, section Expected differences)" || echo "REPRODUCTION FAILED: see the lines above"
exit $FAIL
