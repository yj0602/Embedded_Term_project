#!/bin/bash
# One real-robot trial from the PC: move to the ready pose, then run the SAC policy for 30 s without a pause.
# Usage: ./run_trial.sh [policy folder]
cd "$(dirname "$0")" || exit 1
source /opt/ros/humble/setup.bash
export ROS_DOMAIN_ID=7 ROS_LOCALHOST_ONLY=0 RMW_IMPLEMENTATION=rmw_fastrtps_cpp
PY=${PY:-../.venv/bin/python}
BUNDLE=${1:-policies/sensor36_servo2_sac}

mkdir -p outputs/real_trials
LOG=outputs/real_trials/trial_$(date +%m%d_%H%M%S).jsonl
echo "준비 자세 → SAC 실행 중 (멈추려면 Ctrl+C) ..."
trap : INT  # Ctrl+C stops the policy, which holds the arm; keep this script to show the result.
$PY -B -m pick_place_sac.ros_policy_candidate stream --bundle "$BUNDLE" --prepare --duration 30 --execute > "$LOG"
tail -n 1 "$LOG"
echo "로그: $LOG"
