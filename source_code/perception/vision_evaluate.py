"""Member B: evaluate held-out images against independently measured XY and yaw."""
import argparse
import csv
import json
import math
import time
import hashlib
from pathlib import Path
import cv2
import numpy as np
from .vision import Camera, Detector, DEFAULT_SETTINGS, overlay
from .vision_geometry import wrap_square


def pose_errors(xy, yaw, truth_xy, truth_yaw_deg):
    return (float(np.linalg.norm(np.asarray(xy) - np.asarray(truth_xy)) * 1000),
            abs(math.degrees(wrap_square(yaw - math.radians(truth_yaw_deg)))))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model', help='existing Week 7 checkpoint; omit for HSV fallback')
    p.add_argument('--backend', choices=('auto', 'yolo', 'hsv'))
    p.add_argument('--calibration', required=True)
    p.add_argument('--settings', default=str(DEFAULT_SETTINGS))
    p.add_argument('--truth', required=True, help='CSV: image,x_m,y_m,yaw_deg; paths relative to CSV')
    p.add_argument('--out', required=True)
    p.add_argument('--device', default='cpu')
    a = p.parse_args()
    truth = Path(a.truth)
    with truth.open(newline='', encoding='utf-8-sig') as f:
        rows = list(csv.DictReader(f))
    if not rows:
        p.error('ground truth CSV has no trials')
    validated = []
    for row in rows:
        image = row['image']
        present = row.get('present', '1')
        if present not in ('0','1'):p.error('present must be 0 or 1')
        gt = [float(row[k]) for k in ('x_m', 'y_m', 'yaw_deg')] if present == '1' else [0.,0.,0.]
        if not image or not np.isfinite(gt).all():
            p.error('invalid ground truth row')
        validated.append((image, gt, present == '1'))
    cam = Camera.load(a.calibration)
    detector = Detector(a.model, cam, json.loads(Path(a.settings).read_text(encoding='utf-8')), a.device, a.backend)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=False)
    records = []
    for i, (image, (x, y, yaw), present) in enumerate(validated):
        row = dict(image=image, x_true_m=x, y_true_m=y, yaw_true_deg=yaw,
                   present=present, detected=False, inference_ms='', valid=False, reason='', x_pred_m='', y_pred_m='', yaw_pred_deg='',
                   confidence='', position_error_mm='', yaw_error_deg='')
        frame = cv2.imread(str(truth.parent / image))
        if frame is None:
            row['reason'] = 'image_read_failed'
        elif frame.shape[:2] != (cam.height, cam.width):
            row['reason'] = 'image_size_mismatch'
        else:
            start = time.perf_counter()
            try:
                d = detector.detect(frame)
            except Exception as exc:
                row['reason'] = 'inference_error:' + type(exc).__name__
                records.append(row)
                continue
            row['inference_ms'] = (time.perf_counter()-start)*1000
            row['detected'] = d is not None
            if not present:
                row['reason'] = 'false_positive' if d is not None else 'true_negative'
            elif d is None:
                row['reason'] = 'no_valid_cube'
            else:
                pe, ae = pose_errors(d.xyz[:2], d.yaw, [x, y], yaw)
                row.update(valid=True, reason='ok', x_pred_m=float(d.xyz[0]), y_pred_m=float(d.xyz[1]),
                           yaw_pred_deg=math.degrees(d.yaw), confidence=d.confidence,
                           position_error_mm=pe, yaw_error_deg=ae)
            if not cv2.imwrite(str(out / f'{i:03d}.png'), overlay(frame, d, cam)):
                raise OSError('failed to save overlay')
        records.append(row)
    with (out / 'trials.csv').open('w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=list(records[0])); w.writeheader(); w.writerows(records)
    valid = [r for r in records if r['valid']]
    positives = sum(r['present'] for r in records)
    summary = dict(trials=len(records), valid=len(valid), invalid=positives-len(valid),
                   valid_rate=len(valid)/positives if positives else None,
                   positive_trials=positives, negative_trials=len(records)-positives,
                   false_positives=sum(r['reason']=='false_positive' for r in records),
                   true_negatives=sum(r['reason']=='true_negative' for r in records),
                   processing_errors=sum(r['reason'] in ('image_read_failed','image_size_mismatch') or r['reason'].startswith('inference_error') for r in records))
    for key in ('position_error_mm', 'yaw_error_deg'):
        values = [r[key] for r in valid]
        summary[key] = dict(mean=float(np.mean(values)), max=float(np.max(values)),
                            rmse=float(np.sqrt(np.mean(np.square(values))))) if values else None
    summary['detector_backend'] = detector.backend
    sources = [('calibration',a.calibration),('settings',a.settings),('truth',a.truth)]
    if a.model:
        sources.insert(0, ('model', a.model))
    summary['sha256'] = {key: hashlib.sha256(Path(value).read_bytes()).hexdigest() for key,value in sources}
    (out / 'summary.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
