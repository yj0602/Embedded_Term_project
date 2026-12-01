"""Evaluate rendered MuJoCo images without feeding simulator cube state to perception."""
import argparse
import json
import math
from pathlib import Path

import numpy as np

from .messages import make_record
from .sim_adapter import RenderedFrameAdapter
from .sim_camera import camera_from_pickplace_env
from .vision import DEFAULT_SETTINGS, Detector
from .vision_evaluate import pose_errors


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model', help='existing Week 7 checkpoint; omit for HSV')
    p.add_argument('--backend', choices=('auto', 'yolo', 'hsv'))
    p.add_argument('--settings', default=str(DEFAULT_SETTINGS))
    p.add_argument('--device', default='cpu')
    p.add_argument('--seeds', type=int, nargs='+', default=list(range(10)))
    p.add_argument('--camera', default='top_view')
    p.add_argument('--out', required=True)
    a = p.parse_args()

    # Import only at runtime: unit tests and a physical-only ROS host need no MuJoCo.
    from pick_place_sac.env import PickPlaceEnv
    env = PickPlaceEnv(render_mode='rgb_array')
    try:
        camera = camera_from_pickplace_env(env, a.camera)
        settings = json.loads(Path(a.settings).read_text(encoding='utf-8'))
        detector = Detector(a.model, camera, settings, a.device, a.backend)
        adapter = RenderedFrameAdapter(detector, a.camera)
        rows = []
        for seed in a.seeds:
            # Gym's returned diagnostic is evaluation ground truth only, never detector input.
            truth, _ = env.reset(seed=seed)
            record, _frame = adapter.observe(env.render_camera, float(env.data.time))
            row = dict(seed=seed, valid=record['valid'], x_true_m=float(truth[0]),
                       y_true_m=float(truth[1]), yaw_true_rad=float(truth[3]),
                       x_pred_m=None, y_pred_m=None, yaw_pred_rad=None,
                       position_error_mm=None, yaw_error_deg=None)
            if record['valid']:
                row.update(x_pred_m=record['center_xyz_m'][0], y_pred_m=record['center_xyz_m'][1],
                           yaw_pred_rad=record['yaw_rad'])
                pos, yaw = pose_errors(record['center_xyz_m'][:2], record['yaw_rad'], truth[:2], math.degrees(truth[3]))
                row.update(position_error_mm=pos, yaw_error_deg=yaw)
            rows.append(row)
        valid = [r for r in rows if r['valid']]
        summary = dict(detector_backend=detector.backend, trials=len(rows), valid=len(valid),
                       valid_rate=len(valid) / len(rows) if rows else None,
                       position_error_mm=None, yaw_error_deg=None)
        for name in ('position_error_mm', 'yaw_error_deg'):
            values = [r[name] for r in valid]
            if values:
                summary[name] = dict(mean=float(np.mean(values)), max=float(np.max(values)),
                                     rmse=float(np.sqrt(np.mean(np.square(values)))))
        out = Path(a.out)
        out.mkdir(parents=True, exist_ok=False)
        (out / 'trials.json').write_text(json.dumps(rows, indent=2), encoding='utf-8')
        (out / 'summary.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')
        print(json.dumps(summary, indent=2))
    finally:
        env.close()


if __name__ == '__main__':
    main()
