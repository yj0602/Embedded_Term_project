"""Synthetic geometry and contract checks: no YOLO weights, ROS or robot."""
import contextlib
import io
import json
import math
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import cv2
import numpy as np

from perception import calibrate, vision_evaluate
from perception.messages import Freshness, make_record
from perception.vision import Camera, contour_pose, validate_settings, check_model_contract
from perception.sim_camera import camera_from_pickplace_env


def camera(surface=.013):
    R = np.diag([1., -1., -1.])
    return Camera([[600, 0, 320], [0, 610, 240], [0, 0, 1]], np.zeros(5),
                  R, -R @ np.array([.30, 0, .6]), surface_z_m=surface)


def calibration_dict(cam):
    return dict(K=cam.K.tolist(), dist=cam.dist.tolist(), R=cam.R.tolist(), t=cam.t.tolist(),
                width=cam.width, height=cam.height, surface_z_m=cam.surface_z_m,
                cube_side_m=cam.cube_side_m, validated=True, frame_id='base_link')


class MessageTest(unittest.TestCase):
    def test_invalid_never_reuses_pose(self):
        self.assertEqual(make_record(4), dict(stamp_s=4., frame_id='base_link',
                         center_xyz_m=None, yaw_rad=None, valid=False, confidence=0.))

    def test_valid_uses_team_keys_and_square_yaw(self):
        d = SimpleNamespace(xyz=[.3, 0, .02], yaw=math.pi/2+.2, confidence=.8)
        record = make_record(1, d)
        self.assertAlmostEqual(record['yaw_rad'], .2)
        self.assertEqual(set(record), {'stamp_s','frame_id','center_xyz_m','yaw_rad','valid','confidence'})
        json.dumps(record, allow_nan=False)

    def test_invalid_numbers_rejected(self):
        for stamp in [-1, float('nan')]:
            with self.assertRaises(ValueError):make_record(stamp)
        for xyz, yaw, conf in [([0,0],0,.8), ([0,0,float('nan')],0,.8), ([0,0,0],0,2)]:
            with self.assertRaises(ValueError):
                make_record(0, SimpleNamespace(xyz=xyz, yaw=yaw, confidence=conf))

    def test_stale_future_order_watchdog_and_recovery(self):
        f = Freshness(.5, .05)
        self.assertTrue(f.expired(1))
        self.assertIsNone(f.check(10,10.1,1))
        self.assertEqual(f.check(10,10.2,1.1),'out_of_order_image')
        self.assertEqual(f.check(9,10.2,1.2),'stale_image')
        self.assertEqual(f.check(11,10.2,1.3),'future_image')
        self.assertTrue(f.expired(1.6))
        self.assertIsNone(f.check(10.7,10.8,2))
        self.assertFalse(f.expired(2.1))

    def test_clock_rewind(self):
        f = Freshness()
        f.check(50,50,1)
        self.assertIsNone(f.check(0,0,2))


class GeometryTest(unittest.TestCase):
    def test_tilted_distorted_camera_roundtrip(self):
        cam = camera()
        tilt, _ = cv2.Rodrigues(np.array([.12, -.08, .04]))
        cam.R = tilt @ cam.R
        cam.t = -cam.R @ np.array([.30, 0, .6])
        cam.dist = np.array([.03, -.01, .001, -.001, 0.])
        xyz = np.array([[.27,-.06,.038],[.33,.06,.038],[.39,0,.038]])
        np.testing.assert_allclose(cam.world_at_z(cam.project(xyz),.038), xyz, atol=1e-7)

    def test_real_height_changes_center_z(self):
        cam = camera()
        xy = np.array([[.2875,-.0125],[.3125,-.0125],[.3125,.0125],[.2875,.0125]])
        uv = cam.project(np.c_[xy,np.full(4,cam.surface_z_m+.025)]).round().astype(np.int32)
        frame = np.zeros((480,640,3),np.uint8)
        cv2.fillConvexPoly(frame,uv,(0,220,0))
        settings = {'hsv_ranges': [[[35,65,40],[90,255,255]]]}
        d = contour_pose(frame,np.r_[uv.min(0),uv.max(0)],cam,settings)
        self.assertIsNotNone(d)
        self.assertAlmostEqual(d.xyz[2],.0255)
        self.assertLess(np.linalg.norm(d.xyz[:2]-[.3,0]),.002)

    def test_bad_boxes_and_empty_image(self):
        frame = np.zeros((480,640,3),np.uint8)
        settings = {'hsv_ranges': [[[35,65,40],[90,255,255]]]}
        for box in [[5,5,1,1],[-100,-100,-20,-20],[700,0,800,40],[0,0,float('nan'),10],[1,1,30,30]]:
            self.assertIsNone(contour_pose(frame,box,camera(),settings))

    def test_resolution_and_projection_errors(self):
        cam = camera()
        with self.assertRaises(ValueError):cam.world_at_z([[float('nan'),0]],0)
        with self.assertRaises(ValueError):cam.world_at_z([[320,240]],1)
        with self.assertRaises(ValueError):
            contour_pose(np.zeros((10,10,3),np.uint8),[0,0,9,9],cam,{})

    def test_calibration_load_refuses_unvalidated_and_wrong_frame(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp)/'cam.json'
            data = calibration_dict(camera())
            path.write_text(json.dumps(data));self.assertEqual(Camera.load(path).surface_z_m,.013)
            for key,value in [('validated',False),('frame_id','camera')]:
                bad = dict(data);bad[key]=value;path.write_text(json.dumps(bad))
                with self.assertRaises(ValueError):Camera.load(path)

    def test_settings_and_model_contract(self):
        settings = dict(class_name='cube1',confidence=.45,hsv_ranges=[[[35,65,40],[90,255,255]]])
        validate_settings(settings)
        with self.assertRaises(ValueError):validate_settings(dict(settings, confidence=float('nan')))
        contract = dict(classes=[dict(name='cube1')],image_size=[640,480],kpt_shape=[1,3])
        check_model_contract(contract,{0:'cube1'},camera())
        with self.assertRaises(ValueError):check_model_contract(contract,{0:'person'},camera())
        with self.assertRaises(ValueError):check_model_contract(dict(contract,image_size=[1920,1080]),{0:'cube1'},camera())

    def test_mujoco_camera_conversion_uses_baseframe_not_cube_state(self):
        class Lookup:
            def __init__(self, ident): self.id = ident
        model = SimpleNamespace(camera=lambda name: Lookup(0), site=lambda name: Lookup(0),
                                cam_fovy=np.array([60.]))
        data = SimpleNamespace(cam_xmat=np.eye(3).reshape(1,9), site_xmat=np.eye(3).reshape(1,9),
                               cam_xpos=np.array([[0.,0.,.5]]), site_xpos=np.array([[0.,0.,0.]]))
        env = SimpleNamespace(model=model, data=data, surface_z_m=0., cube_side_length_m=.025)
        cam = camera_from_pickplace_env(env)
        point = np.array([[0.,0.,.025]])
        np.testing.assert_allclose(cam.world_at_z(cam.project(point),.025), point, atol=1e-9)


class CalibrationTest(unittest.TestCase):
    def test_insufficient_intrinsic_images_rejected(self):
        with tempfile.TemporaryDirectory() as temp:
            args = ['calibrate','intrinsics','--images',str(Path(temp)/'*.png'),
                    '--cols','9','--rows','6','--square','.025','--out',str(Path(temp)/'intr.json')]
            with patch('sys.argv',args),self.assertRaisesRegex(ValueError,'at least 10'):
                calibrate.main()

    def test_extrinsics_cli_roundtrip_and_independence(self):
        cam = camera()
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            intr = root/'intr.json';intr.write_text(json.dumps(calibration_dict(cam)))
            xyz = np.array([[x,y,.013] for x in [.24,.30,.40] for y in [-.08,.08]],float)
            val = np.array([[x,y,.013] for x in [.27,.37] for y in [-.04,.04]],float)
            for name, points in [('points',xyz),('validation',val)]:
                np.savetxt(root/(name+'.csv'),np.c_[cam.project(points),points],delimiter=',',header='u,v,x,y,z',comments='')
            args = ['calibrate','extrinsics','--intrinsics',str(intr),'--points',str(root/'points.csv'),
                    '--validation',str(root/'validation.csv'),'--surface-z-m','.013','--out',str(root/'cam.json')]
            with patch('sys.argv',args),contextlib.redirect_stdout(io.StringIO()):calibrate.main()
            loaded = Camera.load(root/'cam.json')
            np.testing.assert_allclose(loaded.world_at_z(cam.project(val),.013),val,atol=1e-6)
            args[args.index('--validation')+1] = str(root/'points.csv')
            with patch('sys.argv',args),self.assertRaisesRegex(ValueError,'independent'):calibrate.main()

    def test_duplicate_points_rejected(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp)/'bad.csv'
            path.write_text('u,v,x,y,z\n1,1,0,0,0\n1,1,0,0,0\n1,1,0,0,0\n1,1,0,0,0\n')
            with self.assertRaises(ValueError):calibrate.load_points(path)


class EvaluationTest(unittest.TestCase):
    def test_positive_negative_and_missing_image_accounting(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            cv2.imwrite(str(root/'image.png'),np.zeros((480,640,3),np.uint8))
            (root/'cam.json').write_text(json.dumps(calibration_dict(camera())))
            (root/'settings.json').write_text('{}')
            (root/'model.pt').write_bytes(b'mock-only')
            (root/'truth.csv').write_text('image,x_m,y_m,yaw_deg,present\nimage.png,.3,0,0,1\nimage.png,,,,0\nmissing.png,.3,0,0,1\n')
            det = SimpleNamespace(xyz=np.array([.303,.004,.0255]),yaw=math.pi/2,confidence=.9)
            args = ['evaluate','--model',str(root/'model.pt'),'--calibration',str(root/'cam.json'),
                    '--settings',str(root/'settings.json'),'--truth',str(root/'truth.csv'),'--out',str(root/'out')]
            with patch('sys.argv',args),patch.object(vision_evaluate,'Detector') as cls,patch.object(vision_evaluate,'overlay',side_effect=lambda f,d,c:f),contextlib.redirect_stdout(io.StringIO()):
                cls.return_value.detect.side_effect=[det,det]
                cls.return_value.backend = 'yolo'
                vision_evaluate.main()
            result = json.loads((root/'out/summary.json').read_text())
            self.assertEqual(result['trials'],3)
            self.assertEqual(result['valid_rate'],.5)
            self.assertEqual(result['false_positives'],1)
            self.assertEqual(result['processing_errors'],1)
            self.assertAlmostEqual(result['position_error_mm']['mean'],5.)
            self.assertAlmostEqual(result['yaw_error_deg']['mean'],0.)


if __name__ == '__main__':
    unittest.main()
