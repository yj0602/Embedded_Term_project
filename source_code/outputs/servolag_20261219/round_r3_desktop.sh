#!/bin/bash
# Round 3 (12/19 night): same pipeline as round_r2_desktop.sh with teacher v11gR (v11gP + placing point 8.5 mm short
# of the target + 10 mm more approach / carry height; see teacher_v11gR.py, A_PROGRESS_LOG). Run on the desktop
# (W from env, default 16; PY from env). Seeds: demos 50000-, DAgger 50400-, SAC 50100 50101; names r3*.
# Teacher gate (eval_teacher_v11gR.json, dev 36000): 0:0:0 25/30, 0.04:6:0:1.3:1 27/30, 0.08:7:0:1.8:1.5 28/30
# (central 3/3 each); v11gP 23 / 26 / 20.
set -u
D=outputs/servolag_20261219; R=outputs/ref_teacher_20261209; PY=${PY:-../.venv/Scripts/python.exe}  # other venv: PY=... (Linux: ../.venv/bin/python)
EV="$D/eval_real.py --conds 0:0:0 0.04:6:0:1.3:1 --control $D/policy_control_cmd.yaml"  # --control last: --conds takes several values
export PYTHONUNBUFFERED=1 PYTHONWARNINGS=ignore REF_TEACHER=teacher_v11gR
W=${W:-16}
best() {  # best agent in an eval_real.py report
$PY - "$1" <<'PY'
import json, sys
r = json.load(open(sys.argv[1]))["report"]
def score(k):
    v = r[k]
    return (v["0:0:0"]["central"]["summary"]["is_success"] == 3,
            v["0:0:0"]["dev"]["summary"]["is_success"] + v["0.04:6:0:1.3:1"]["dev"]["summary"]["is_success"])
print(max(r, key=score).replace("\\", "/"))
PY
}
OK=$($PY - <<'PY'
import json
r = json.load(open("outputs/servolag_20261219/eval_teacher_v11gR.json"))["report"]["teacher:teacher_v11gR"]
print(int(r["0.04:6:0:1.3:1"]["dev"]["summary"]["is_success"] >= 25 and r["0:0:0"]["dev"]["summary"]["is_success"] >= 22))
PY
)
echo "teacher gate passed: $OK"
[ "$OK" -eq 1 ] || { echo "teacher gate failed, stopping"; exit 0; }

$PY -B $D/collect_real.py --out $D/demos_v11gR --first 50000 --count 300 --workers $W > $D/collect_r3_demos.log 2>&1; tail -1 $D/collect_r3_demos.log
for s in 6 7 8; do
  OMP_NUM_THREADS=2 $PY -B $R/train_bc.py --run r3bc_seed$s --seed $s --pi-arch 256,256,256 --save-at 32000,64000 --data $D/demos_v11gR > $D/r3bc_seed$s.log 2>&1 &
done; wait
$PY -B $EV $(for s in 6 7 8; do echo -n "$R/r3bc_seed$s/policy_bc_32000.zip $R/r3bc_seed$s/policy_bc_64000.zip "; done) \
  --workers $W --out $D/eval_r3bc.json > $D/eval_r3bc.log 2>&1; cat $D/eval_r3bc.log
B1=$(best $D/eval_r3bc.json); echo "DAgger student: $B1"

$PY -B $D/collect_real.py --out $D/dagger_v11gR/iter1 --first 50400 --count 150 --policy $B1 --beta .5 --workers $W > $D/collect_r3_dagger.log 2>&1; tail -1 $D/collect_r3_dagger.log
for s in 6 7 8; do
  OMP_NUM_THREADS=2 $PY -B $R/train_bc.py --run r3dag_seed$s --seed $s --pi-arch 256,256,256 --save-at 32000,64000 --data $D/demos_v11gR $D/dagger_v11gR/iter1 > $D/r3dag_seed$s.log 2>&1 &
done; wait
$PY -B $EV $(for s in 6 7 8; do echo -n "$R/r3dag_seed$s/policy_bc_32000.zip $R/r3dag_seed$s/policy_bc_64000.zip "; done) \
  --workers $W --out $D/eval_r3dag.json > $D/eval_r3dag.log 2>&1; cat $D/eval_r3dag.log
B2=$(best $D/eval_r3dag.json); echo "SAC init: $B2"

for s in 50100 50101; do
  $PY -B $D/train_sac_real.py --run sacr3_s$s --seed $s --init $B2 --total 30000 --data $D/demos_v11gR $D/dagger_v11gR/iter1 > $D/sacr3_s$s.log 2>&1 &
done; wait
Q=""; for s in 50100 50101; do for k in 10000 15000 20000 25000 30000; do Q="$Q $D/sacr3_s$s/policy_sac_$k.zip"; done; done
$PY -B $EV $B2 $Q --workers $W --out $D/eval_sacr3.json > $D/eval_sacr3.log 2>&1; cat $D/eval_sacr3.log
echo "best overall: $(best $D/eval_sacr3.json)"
