"""Quantify missing observations and teacher disagreement across similar states."""

import argparse
from pathlib import Path

import numpy as np

from .student_pilot import PHASES, save_json


def analyze(paths):
    tables = []
    for path in paths:
        with np.load(path) as archive:
            tables.append([archive[k] for k in ["episode", "obs", "expert", "label", "phase"]])
    episode, sensor, truth, label, phase = [np.concatenate(col) for col in zip(*tables, strict=True)]
    missing = sensor[:,30] < .5
    first = np.r_[True, episode[1:] != episode[:-1]]
    stage_summary = {}
    for i, name in enumerate(PHASES):
        part = phase == i
        stage_summary[name] = dict(n=int(part.sum()), valid=int((part & ~missing).sum()))
    durations = []
    for e in np.unique(episode):
        subset = missing[episode == e]
        boundaries = np.flatnonzero(np.diff(np.r_[False, subset, False]))
        durations.extend(((boundaries[1::2]-boundaries[::2])*.04).tolist())
    comparisons = []
    for mask in [first & missing, missing & ((phase == 4) | (phase == 5) | (phase == 6))]:
        idx = np.flatnonzero(mask)
        if len(idx) < 2:
            comparisons.append(dict(n=len(idx)))
            continue
        vectors = sensor[idx].astype(np.float64)
        norms = (vectors*vectors).sum(axis=1)
        batch_episode = episode[idx]
        source, match, distance = [], [], []
        for start in range(0, len(idx), 128):
            rows = slice(start, start+128)
            dist = norms[rows, None] + norms[None, :] - 2*(vectors[rows] @ vectors.T)
            dist[batch_episode[rows, None] == batch_episode[None, :]] = np.inf
            closest = np.argmin(dist, axis=1)
            best = dist[np.arange(len(closest)), closest]
            good = np.isfinite(best)
            source.extend((start+np.flatnonzero(good)).tolist())
            match.extend(closest[good].tolist())
            distance.extend(best[good].tolist())
        a, b = idx[source], idx[match]
        rms = np.sqrt(np.maximum(distance, 0) / 33)
        action_error = np.abs(label[a]-label[b]).mean(axis=1)
        cube_mm = 1000*np.linalg.norm((truth[a, 27:29]-truth[b, 27:29]) * [.04,.06], axis=1)
        focus = np.flatnonzero(rms <= .02)
        top = sorted(focus.tolist(), key=lambda i: action_error[i], reverse=True)[:5]
        comparisons.append(dict(n=len(idx), matched=len(a), rms_sensor_p50=float(np.median(rms)) if len(a) else None,
              close_pairs=len(focus), action_mae_close_p50=float(np.median(action_error[focus])) if len(focus) else None,
              cube_xy_close_mm_p50=float(np.median(cube_mm[focus])) if len(focus) else None,
              examples=[dict(episode=[int(episode[a[i]]),int(episode[b[i]])],
                  sensor_rms=float(rms[i]), cube_separation_mm=float(cube_mm[i]), action_mae=float(action_error[i]),
                  labels=[label[a[i]].tolist(),label[b[i]].tolist()]) for i in top]))
    return dict(episodes=int(first.sum()), transitions=len(episode), by_phase=stage_summary,
                missing_duration_s=[float(x) for x in np.percentile(durations,[50,90,100])] if durations else None,
                aliasing=dict(ready=comparisons[0], late=comparisons[1]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, nargs="+", required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    save_json(args.out, analyze(args.data))


if __name__ == "__main__":
    main()
