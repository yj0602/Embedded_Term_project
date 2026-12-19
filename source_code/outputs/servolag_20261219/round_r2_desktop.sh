#!/bin/bash
# DESKTOP COPY of round_r2.sh (same pipeline, other seeds: demos 49000-, DAgger 49400-, SAC 49100 49101; W from env,
# default 12; PY from env; names end in d). Run alongside the laptop run to get a second, independent candidate set.
# Retraining for the real robot, second 12/19 measurement (servo P gain 16 -> 32) and C's P 32 logs
# (outputs/real_logs_20261219). Joints follow the command late (C: pan / lift / flex ~140 ms, elbow ~160 ms, roll
# ~220 ms; the lag fell with the gain, and first-order + short dead-time fits the logs better than a pure delay);
# lift settles short by gravity (2 ticks at the ready pose, 22-31 ticks in front of the cube); while descending the
# gripper ran 8-10 mm past the grasp point.
# real_servo.RandomRealServo (each 0 with p 0.25): first-order response BASE_TAU x U(0.7, 1.8), dead time
# U(0, 80) ms, deadband U{5..7} ticks, gravity lift sag x U(0.5, 1.5) (scale 1: ~0.04 rad in front of the cube).
# Action base xyz_reference: command (team decision, POLICY_INTEGRATION.md; C's adapter has it).
# Teacher v11gP (v11gC judging at the settle pose FK(sent + sag)).
# (The first round_real run, 150-250 ms sensing lag and teacher v11gC, was stopped after its demonstrations when the
# new measurement arrived; its demos_v11gC and partial realbc_seed* runs are kept, unused.)
# Same pipeline as v11g (ref_teacher_20261209/v11g_round.sh):
#  0. teacher gate (eval_teacher_v11gP_g.json, dev 36000): >= 25/30 under 0.04:6:0:1.3:1 and >= 22/30 under 0:0:0,
#     else stop. The teacher gives 26 / 23 (central 3/3 both; harsh 0.08:7:0:1.8:1.5 20/30; every loss after the
#     release, in the 2 s hold); 0:0:0 lowered from 25 to 22 for the 12/21 deadline, the real-robot condition first;
#  1. 300 demonstrations (seeds 48200-48499), 256x3 actor BC seeds 2 4 5 (32k, 64k), evaluate;
#  2. DAgger iteration 1 (v11gP labels, beta 0.5, 150 episodes, seeds 48600+) from the best BC, BC again, evaluate;
#  3. BC-regularized SAC (demo weight 1000, seeds 48100 48101, 30k) from the best DAgger BC, evaluate.
# Evaluation conditions "dead_time:deadband:const_sag:response:gravity_sag": 0:0:0 (simulation as before) and
# 0.04:6:0:1.3:1 (fitted to C's P 32 log). Selection: central 3/3 under 0:0:0 first, then dev successes under both.
set -u
D=outputs/servolag_20261219; R=outputs/ref_teacher_20261209; PY=${PY:-../.venv/Scripts/python.exe}  # other venv: PY=... (Linux: ../.venv/bin/python)
EV="$D/eval_real.py --conds 0:0:0 0.04:6:0:1.3:1 --control $D/policy_control_cmd.yaml"  # --control last: --conds takes several values
export PYTHONUNBUFFERED=1 PYTHONWARNINGS=ignore REF_TEACHER=teacher_v11gP
W=${W:-12}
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
r = json.load(open("outputs/servolag_20261219/eval_teacher_v11gP_g.json"))["report"]["teacher:teacher_v11gP"]
print(int(r["0.04:6:0:1.3:1"]["dev"]["summary"]["is_success"] >= 25 and r["0:0:0"]["dev"]["summary"]["is_success"] >= 22))
PY
)
echo "teacher gate passed: $OK"
[ "$OK" -eq 1 ] || { echo "teacher gate failed, stopping"; exit 0; }

$PY -B $D/collect_real.py --out $D/demos_v11gP_d --first 49000 --count 300 --workers $W > $D/collect_r2d_demos.log 2>&1; tail -1 $D/collect_r2d_demos.log
for s in 6 7 8; do
  $PY -B $R/train_bc.py --run r2dbc_seed$s --seed $s --pi-arch 256,256,256 --save-at 32000,64000 --data $D/demos_v11gP_d > $D/r2dbc_seed$s.log 2>&1 &
done; wait
$PY -B $EV $(for s in 6 7 8; do echo -n "$R/r2dbc_seed$s/policy_bc_32000.zip $R/r2dbc_seed$s/policy_bc_64000.zip "; done) \
  --workers $W --out $D/eval_r2dbc.json > $D/eval_r2dbc.log 2>&1; cat $D/eval_r2dbc.log
B1=$(best $D/eval_r2dbc.json); echo "DAgger student: $B1"

$PY -B $D/collect_real.py --out $D/dagger_v11gP_d/iter1 --first 49400 --count 150 --policy $B1 --beta .5 --workers $W > $D/collect_r2d_dagger.log 2>&1; tail -1 $D/collect_r2d_dagger.log
for s in 6 7 8; do
  $PY -B $R/train_bc.py --run r2ddag_seed$s --seed $s --pi-arch 256,256,256 --save-at 32000,64000 --data $D/demos_v11gP_d $D/dagger_v11gP_d/iter1 > $D/r2ddag_seed$s.log 2>&1 &
done; wait
$PY -B $EV $(for s in 6 7 8; do echo -n "$R/r2ddag_seed$s/policy_bc_32000.zip $R/r2ddag_seed$s/policy_bc_64000.zip "; done) \
  --workers $W --out $D/eval_r2ddag.json > $D/eval_r2ddag.log 2>&1; cat $D/eval_r2ddag.log
B2=$(best $D/eval_r2ddag.json); echo "SAC init: $B2"

for s in 49100 49101; do
  $PY -B $D/train_sac_real.py --run sacr2d_s$s --seed $s --init $B2 --total 30000 --data $D/demos_v11gP_d $D/dagger_v11gP_d/iter1 > $D/sacr2d_s$s.log 2>&1 &
done; wait
Q=""; for s in 49100 49101; do for k in 10000 15000 20000 25000 30000; do Q="$Q $D/sacr2d_s$s/policy_sac_$k.zip"; done; done
$PY -B $EV $B2 $Q --workers $W --out $D/eval_sacr2d.json > $D/eval_sacr2d.log 2>&1; cat $D/eval_sacr2d.log
echo "best overall: $(best $D/eval_sacr2d.json)"
