#!/bin/bash
# Resume of round_r2.sh on the laptop from the BC evaluation (12/19). In the first run every eval line got no agents
# (--conds before the agents swallowed them; fixed by putting --control last), so DAgger and SAC had no input. Kept and
# reused: demos_v11gP (300, 221 successful) and r2bc_seed2/4/5 (complete). Stopped and unused: r2dag_seed* and
# r2dagb_seed* (started without DAgger data). Same steps and seeds; DAgger BC runs are named r2dagc_seed*.
set -u
D=outputs/servolag_20261219; R=outputs/ref_teacher_20261209; PY=../.venv/Scripts/python.exe
EV="$D/eval_real.py --conds 0:0:0 0.04:6:0:1.3:1 --control $D/policy_control_cmd.yaml"  # --control last: --conds takes several values
export PYTHONUNBUFFERED=1 PYTHONWARNINGS=ignore REF_TEACHER=teacher_v11gP
W=6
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
$PY -B $EV $(for s in 2 4 5; do echo -n "$R/r2bc_seed$s/policy_bc_32000.zip $R/r2bc_seed$s/policy_bc_64000.zip "; done) \
  --workers $W --out $D/eval_r2bc.json > $D/eval_r2bc.log 2>&1; cat $D/eval_r2bc.log
B1=$(best $D/eval_r2bc.json); echo "DAgger student: $B1"

$PY -B $D/collect_real.py --out $D/dagger_v11gP/iter1 --first 48600 --count 150 --policy $B1 --beta .5 --workers $W > $D/collect_r2_dagger.log 2>&1; tail -1 $D/collect_r2_dagger.log
for s in 2 4 5; do
  $PY -B $R/train_bc.py --run r2dagc_seed$s --seed $s --pi-arch 256,256,256 --save-at 32000,64000 --data $D/demos_v11gP $D/dagger_v11gP/iter1 > $D/r2dagc_seed$s.log 2>&1 &
done; wait
$PY -B $EV $(for s in 2 4 5; do echo -n "$R/r2dagc_seed$s/policy_bc_32000.zip $R/r2dagc_seed$s/policy_bc_64000.zip "; done) \
  --workers $W --out $D/eval_r2dagc.json > $D/eval_r2dagc.log 2>&1; cat $D/eval_r2dagc.log
B2=$(best $D/eval_r2dagc.json); echo "SAC init: $B2"

for s in 48100 48101; do
  $PY -B $D/train_sac_real.py --run sacr2_s$s --seed $s --init $B2 --total 30000 --data $D/demos_v11gP $D/dagger_v11gP/iter1 > $D/sacr2_s$s.log 2>&1 &
done; wait
Q=""; for s in 48100 48101; do for k in 10000 15000 20000 25000 30000; do Q="$Q $D/sacr2_s$s/policy_sac_$k.zip"; done; done
$PY -B $EV $B2 $Q --workers $W --out $D/eval_sacr2.json > $D/eval_sacr2.log 2>&1; cat $D/eval_sacr2.log
echo "best overall: $(best $D/eval_sacr2.json)"
