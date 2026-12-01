import json
import unittest

import numpy as np

from perception.policy_adapter import JsonCubeDetector, record_to_cube_detection


class FakeCubeDetection:
    def __init__(self, plane_xy_m, yaw_rad, captured_at_s):
        self.plane_xy_m = plane_xy_m
        self.yaw_rad = yaw_rad
        self.captured_at_s = captured_at_s


def valid_record(stamp=101.25):
    return dict(stamp_s=stamp, frame_id='base_link', center_xyz_m=[.300, -.020, .0125],
                yaw_rad=.2, valid=True, confidence=.9)


class PolicyAdapterTests(unittest.TestCase):
    def test_maps_only_current_contract_fields(self):
        detection = record_to_cube_detection(valid_record(), .25, FakeCubeDetection)
        np.testing.assert_allclose(detection.plane_xy_m, [.3, -.02])
        self.assertEqual(detection.yaw_rad, .2)
        self.assertEqual(detection.captured_at_s, .25)

    def test_invalid_and_wrong_frame_never_create_pose(self):
        for change in ({'valid': False}, {'frame_id': 'camera'}, {'center_xyz_m': [0, 0]},
                       {'yaw_rad': float('nan')}, {'confidence': 1.1}):
            record = valid_record(); record.update(change)
            self.assertIsNone(record_to_cube_detection(record, .1, FakeCubeDetection))

    def test_duplicate_and_out_of_order_stamps_are_not_fresh(self):
        adapter = JsonCubeDetector(100., FakeCubeDetection)
        self.assertTrue(adapter.ingest(json.dumps(valid_record(100.1))))
        self.assertAlmostEqual(adapter.detect().captured_at_s, .1)
        self.assertIsNone(adapter.detect())
        self.assertFalse(adapter.ingest(valid_record(100.1)))
        self.assertFalse(adapter.ingest(valid_record(100.0)))
        self.assertTrue(adapter.ingest(valid_record(100.2)))
        self.assertAlmostEqual(adapter.detect().captured_at_s, .2)

    def test_invalid_newer_frame_consumes_stamp_but_does_not_invent_pose(self):
        adapter = JsonCubeDetector(100., FakeCubeDetection)
        missing = valid_record(100.1); missing['valid'] = False
        self.assertFalse(adapter.ingest(missing))
        self.assertIsNone(adapter.detect())
        self.assertFalse(adapter.ingest(valid_record(100.1)))


if __name__ == '__main__':
    unittest.main()
