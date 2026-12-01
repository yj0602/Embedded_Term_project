import math, unittest
import numpy as np
import cv2
from perception.vision_geometry import HALF, wrap_square
from perception.vision import Camera, Detector, contour_pose
from perception.sim_adapter import RenderedFrameAdapter
from perception.vision_evaluate import pose_errors

SURFACE = 0.0  # Synthetic test plane, not a hardware measurement.

def corners_xy(center, yaw):
    c, s = np.cos(yaw), np.sin(yaw)
    return np.array([[-HALF,-HALF],[-HALF,HALF],[HALF,-HALF],[HALF,HALF]]) @ np.array([[c,s],[-s,c]]) + center[:2]

class VisionTest(unittest.TestCase):
    def setUp(self):
        R=np.diag([1.,-1.,-1.]);origin=np.array([.30,0,.5]);self.cam=Camera([[500,0,320],[0,500,240],[0,0,1]],np.zeros(5),R,-R@origin)
    def test_yaw_symmetry(self):
        for k in range(-4, 5):
            self.assertAlmostEqual(wrap_square(.23 + k * math.pi / 2), .23)
    def test_pose_errors(self):
        pos, yaw = pose_errors([.303, .004], math.radians(100), [.300, 0], 10)
        self.assertAlmostEqual(pos, 5.)
        self.assertAlmostEqual(yaw, 0.)
    def test_projection(self):
        xyz=np.array([[.27,.06,SURFACE+.025],[.39,0,SURFACE+.025]])
        np.testing.assert_allclose(self.cam.world_at_z(self.cam.project(xyz),SURFACE+.025),xyz,atol=1e-9)
        wrong=self.cam.world_at_z(self.cam.project(xyz),SURFACE)
        self.assertGreater(np.linalg.norm(wrong[:,:2]-xyz[:,:2]),.001)
    def test_synthetic_cube(self):
        center=np.array([.313,-.024]);yaw=.34
        corners=corners_xy(center,yaw)[[0,1,3,2]]
        uv=self.cam.project(np.c_[corners,np.full(4,SURFACE+.025)]).round().astype(np.int32)
        img=np.zeros((480,640,3),np.uint8);cv2.fillConvexPoly(img,uv,(0,220,0))
        box=np.r_[uv.min(0),uv.max(0)]
        settings={'hsv_ranges':[[[35,65,40],[90,255,255]]],'min_area_px':35}
        d=contour_pose(img,box,self.cam,settings);self.assertIsNotNone(d);self.assertLess(np.linalg.norm(d.xyz[:2]-center),.002);self.assertLess(abs(wrap_square(d.yaw-yaw)),.10)
        self.assertIsNone(contour_pose(np.zeros_like(img),box,self.cam,settings))
    def test_hsv_backend_needs_no_yolo_checkpoint(self):
        center=np.array([.313,-.024]); corners=corners_xy(center,.1)[[0,1,3,2]]
        uv=self.cam.project(np.c_[corners,np.full(4,.025)]).round().astype(np.int32)
        img=np.zeros((480,640,3),np.uint8);cv2.fillConvexPoly(img,uv,(0,220,0))
        detector=Detector(None,self.cam,{'backend':'auto','class_name':'cube1','confidence':.45,'hsv_ranges':[[[35,65,40],[90,255,255]]]},'cpu')
        self.assertEqual(detector.backend,'hsv')
        self.assertIsNotNone(detector.detect(img))
    def test_rendered_adapter_uses_frame_not_simulator_state(self):
        class FakeDetector:
            def __init__(self): self.frame=None
            def detect(self, frame): self.frame=frame; return None
        detector=FakeDetector(); adapter=RenderedFrameAdapter(detector)
        # MuJoCo supplies RGB; red proves the adapter actually converts to BGR.
        rgb=np.zeros((480,640,3),np.uint8);rgb[0,0]=(255,0,0)
        record,bgr=adapter.observe(lambda camera: rgb, 2.0)
        self.assertEqual(record['frame_id'],'base_link');self.assertFalse(record['valid'])
        np.testing.assert_array_equal(bgr[0,0],[0,0,255])
        self.assertIs(detector.frame,bgr)

if __name__=='__main__':unittest.main()
