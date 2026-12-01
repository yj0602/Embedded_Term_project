"""Inspect initial placements and optionally save frames from both cameras."""

import argparse
from pathlib import Path

from .env import CAMERAS, PickPlaceEnv


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=0, help="first seed to inspect")
    parser.add_argument("--seed-count", type=int, default=1, help="number of consecutive seeds")
    parser.add_argument("--save-dir", type=Path, help="save Top and Front PNGs here")
    args = parser.parse_args()
    if args.seed < 0 or args.seed_count < 1:
        parser.error("--seed must be nonnegative and --seed-count must be positive")

    env = PickPlaceEnv(render_mode="rgb_array" if args.save_dir else None)
    try:
        print(f"target_xy={env.target_center_xy_m.tolist()} side={env.target_side_length_m:.3f} m")
        print(f"floor_z={env.surface_z_m:.10f} m; cube_side={env.cube_side_length_m:.3f} m")
        if args.save_dir:
            import cv2

            args.save_dir.mkdir(parents=True, exist_ok=True)
        for seed in range(args.seed, args.seed + args.seed_count):
            (x, y, z, yaw), info = env.reset(seed=seed)
            print(
                f"seed={seed:03d} x={x:.6f} y={y:+.6f} z={z:.6f} yaw={yaw:+.6f} "
                f"floor_contact_at_reset={info['cube_floor_contact']} "
                f"other_contacts={info['cube_other_contacts']}"
            )
            if args.save_dir:
                for camera in CAMERAS:
                    rgb = env.render_camera(camera)
                    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
                    ok, contents = cv2.imencode(".png", bgr)
                    path = args.save_dir / f"seed-{seed:03d}-{camera}.png"
                    if not ok:
                        raise RuntimeError(f"Could not encode {path}")
                    path.write_bytes(contents.tobytes())
                    print(f"  saved {path}")
    finally:
        env.close()


if __name__ == "__main__":
    main()
