"""Member B cube perception: optional YOLO ROI or HSV contour -> base_link pose."""
from dataclasses import dataclass
from pathlib import Path
import argparse,json,math
import cv2
import numpy as np
from .vision_geometry import wrap_square

DEFAULT_SETTINGS = Path(__file__).with_name("config") / "vision.json"

def validate_settings(settings):
    if not isinstance(settings.get('class_name'), str) or not settings['class_name']:
        raise ValueError('class_name required')
    if not 0 <= float(settings['confidence']) <= 1:
        raise ValueError('invalid confidence')
    if settings.get('backend', 'auto') not in ('auto', 'yolo', 'hsv'):
        raise ValueError('backend must be auto, yolo or hsv')
    area = settings.get('min_area_px', 35)
    if not np.isfinite(area) or area <= 0:
        raise ValueError('invalid contour area')
    ranges = np.asarray(settings['hsv_ranges'], dtype=float)
    if (ranges.ndim != 3 or ranges.shape[1:] != (2, 3) or len(ranges) == 0
            or not np.isfinite(ranges).all() or (ranges < 0).any()
            or (ranges > [179, 255, 255]).any() or (ranges[:, 0] > ranges[:, 1]).any()):
        raise ValueError('invalid HSV ranges')

def check_model_contract(contract, names, camera):
    expected = {i: item['name'] for i, item in enumerate(contract['classes'])}
    actual = {int(i): name for i, name in names.items()} if isinstance(names, dict) else dict(enumerate(names))
    if expected != actual or contract.get('image_size') != [camera.width, camera.height]:
        raise ValueError('model classes or image size disagree with contract')
    if contract.get('kpt_shape') != [1, 3]:
        raise ValueError('expected course one-keypoint pose model contract')

@dataclass
class Camera:
    K: np.ndarray
    dist: np.ndarray
    R: np.ndarray # base -> camera
    t: np.ndarray
    width: int=640
    height: int=480
    surface_z_m: float = 0.0
    cube_side_m: float = 0.025
    def __post_init__(self):
        if (not isinstance(self.width, int) or not isinstance(self.height, int)
                or min(self.width, self.height) <= 0
                or not np.isfinite([self.surface_z_m, self.cube_side_m]).all()
                or not np.isclose(self.cube_side_m, .025)):
            raise ValueError('invalid image size, surface height or assigned 25 mm cube')
        self.K=np.asarray(self.K,float).reshape(3,3);self.dist=np.asarray(self.dist,float).reshape(-1);self.R=np.asarray(self.R,float).reshape(3,3);self.t=np.asarray(self.t,float).reshape(3)
        if len(self.dist) not in (4,5,8,12,14) or not np.allclose(self.K[2], [0,0,1]):
            raise ValueError('unsupported distortion vector or intrinsic matrix')
        if not np.isfinite(np.r_[self.K.ravel(),self.dist,self.R.ravel(),self.t]).all() or self.K[0,0]<=0 or self.K[1,1]<=0 or not np.allclose(self.R.T@self.R,np.eye(3),atol=1e-4) or not np.isclose(np.linalg.det(self.R),1,atol=1e-4): raise ValueError('invalid camera calibration')
    @classmethod
    def load(cls,path):
        d=json.loads(Path(path).read_text(encoding='utf-8'))
        if d.get('validated') is not True or d.get('frame_id') != 'base_link':
            raise ValueError('require validated base_link calibration; run calibrate extrinsics')
        return cls(**{k:d[k] for k in ('K','dist','R','t','width','height','surface_z_m','cube_side_m')})
    def world_at_z(self,uv,z):
        uv=np.asarray(uv,float).reshape(-1,1,2)
        if not np.isfinite(uv).all() or not np.isfinite(z):
            raise ValueError('nonfinite projection input')
        und=cv2.undistortPoints(uv,self.K,self.dist).reshape(-1,2)
        rays=np.c_[und,np.ones(len(und))]@self.R
        origin=-self.R.T@self.t
        if np.any(abs(rays[:,2])<1e-8): raise ValueError('ray parallel to surface')
        lam=(z-origin[2])/rays[:,2]
        if np.any(lam<=0): raise ValueError('intersection behind camera')
        return origin+lam[:,None]*rays
    def project(self,xyz):
        rvec,_=cv2.Rodrigues(self.R); uv,_=cv2.projectPoints(np.asarray(xyz,float),rvec,self.t,self.K,self.dist);return uv.reshape(-1,2)

@dataclass
class Detection:
    xyz: np.ndarray
    yaw: float
    confidence: float
    corners: np.ndarray
    bbox: np.ndarray

class Detector:
    """Detector with a dependency-free HSV route and an optional course YOLO route.

    ``auto`` deliberately selects YOLO only when a checkpoint was supplied.  It
    does not silently switch algorithms after a YOLO miss: that would conceal a
    model failure in an accuracy evaluation.
    """
    def __init__(self, model_path, calibration, settings, device='cpu', backend=None):
        validate_settings(settings)
        selected = backend or settings.get('backend', 'auto')
        if selected not in ('auto', 'yolo', 'hsv'):
            raise ValueError('backend must be auto, yolo or hsv')
        if selected == 'auto':
            selected = 'yolo' if model_path else 'hsv'
        self.backend = selected
        self.camera=calibration; self.settings=settings;self.device=device; self.model=None
        if self.backend == 'hsv':
            return
        if not model_path:
            raise ValueError('a model path is required when backend=yolo')
        if not Path(model_path).is_file():
            raise FileNotFoundError(model_path)
        import os
        os.environ['YOLO_AUTOINSTALL'] = 'false'
        from ultralytics import YOLO
        self.model=YOLO(str(model_path))
        names=self.model.names
        items=names.items() if isinstance(names,dict) else enumerate(names)
        ids=[int(i) for i,name in items if name == settings['class_name']]
        if len(ids)!=1: raise ValueError('cube class missing or ambiguous; use team-trained checkpoint')
        self.class_id=ids[0]
        contract_path=Path(model_path).with_suffix('.vision.json')
        if not contract_path.is_file():
            raise ValueError('missing course model contract (.vision.json)')
        contract=json.loads(contract_path.read_text(encoding='utf-8'))
        # Course contract is checked against the actual camera geometry below.
        check_model_contract(contract, names, calibration)
    def detect(self,frame):
        if frame is None or frame.dtype != np.uint8 or frame.ndim != 3 or frame.shape[2] != 3:
            raise ValueError('expected uint8 BGR image')
        if frame.shape[:2]!=(self.camera.height,self.camera.width): raise ValueError('image dimensions differ from calibration')
        if self.backend == 'hsv':
            return contour_pose(frame, [0, 0, self.camera.width, self.camera.height],
                                self.camera, self.settings,
                                hsv_confidence(frame, self.settings))
        pred=self.model.predict(frame,imgsz=640,conf=self.settings['confidence'],classes=[self.class_id],device=self.device,verbose=False)[0]
        if pred.boxes is None or not len(pred.boxes):return None
        boxes=pred.boxes.xyxy.detach().cpu().numpy(); conf=pred.boxes.conf.detach().cpu().numpy()
        for i in np.argsort(-conf):
            d=contour_pose(frame,boxes[i],self.camera,self.settings,float(conf[i]))
            if d is not None:return d
        return None

def hsv_confidence(frame, settings):
    """Bounded contour-quality score; it is not a YOLO probability."""
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    mask = np.zeros(hsv.shape[:2], np.uint8)
    for lo, hi in settings['hsv_ranges']:
        mask |= cv2.inRange(hsv, np.array(lo, np.uint8), np.array(hi, np.uint8))
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return 0.0
    contour = max(contours, key=cv2.contourArea)
    rect = cv2.minAreaRect(contour)
    a, b = rect[1]
    if min(a, b) <= 0:
        return 0.0
    shape = min(a, b) / max(a, b)
    fill = min(1.0, cv2.contourArea(contour) / (a * b))
    return float(np.clip(shape * fill, 0.0, 1.0))

def contour_pose(frame,bbox,camera,settings,confidence=1.):
    """Convert contour points to metric plane BEFORE fitting orientation (perspective safe)."""
    bbox=np.asarray(bbox,float)
    if bbox.shape!=(4,) or not np.isfinite(bbox).all():return None
    if bbox[2] <= bbox[0] or bbox[3] <= bbox[1]:return None
    if not np.isfinite(confidence) or not 0 <= confidence <= 1:return None
    if frame is None or frame.dtype != np.uint8 or frame.ndim != 3 or frame.shape[2] != 3:
        raise ValueError('expected uint8 BGR image')
    if frame.shape[:2] != (camera.height, camera.width):
        raise ValueError('image dimensions differ from calibration')
    h,w=frame.shape[:2]; x1,y1,x2,y2=np.round(bbox).astype(int)
    x1=max(0,x1-4);y1=max(0,y1-4);x2=min(w,x2+5);y2=min(h,y2+5)
    if x1>=w or y1>=h or x2<=0 or y2<=0:return None
    if x2-x1<6 or y2-y1<6:return None
    hsv=cv2.cvtColor(frame[y1:y2,x1:x2],cv2.COLOR_BGR2HSV);mask=np.zeros(hsv.shape[:2],np.uint8)
    for lo,hi in settings['hsv_ranges']:mask|=cv2.inRange(hsv,np.array(lo,np.uint8),np.array(hi,np.uint8))
    mask=cv2.morphologyEx(mask,cv2.MORPH_OPEN,np.ones((3,3),np.uint8))
    contours,_=cv2.findContours(mask,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
    if not contours:return None
    c=max(contours,key=cv2.contourArea)
    if cv2.contourArea(c)<settings.get('min_area_px',35):return None
    p=c.reshape(-1,2)+[x1,y1]
    if np.any(p[:,0]<=0) or np.any(p[:,0]>=w-1) or np.any(p[:,1]<=0) or np.any(p[:,1]>=h-1):return None
    try:metric=camera.world_at_z(p,camera.surface_z_m+camera.cube_side_m)[:,:2].astype(np.float32)
    except ValueError:return None
    rect=cv2.minAreaRect(metric); (cx,cy),(a,b),_=rect
    if min(a,b)<.017 or max(a,b)>.035 or min(a,b)/max(a,b)<.72:return None
    fill=cv2.contourArea(metric.reshape(-1,1,2))/(a*b)
    if fill<.75:return None
    corners=cv2.boxPoints(rect); edge=corners[1]-corners[0];yaw=wrap_square(math.atan2(float(edge[1]),float(edge[0])))
    return Detection(np.array([cx,cy,camera.surface_z_m+camera.cube_side_m/2]),float(yaw),confidence,corners,bbox)

def overlay(frame,d,camera):
    out=frame.copy()
    if d is None:cv2.putText(out,'NO VALID CUBE',(12,25),cv2.FONT_HERSHEY_SIMPLEX,.6,(0,0,255),2);return out
    uv=camera.project(np.c_[d.corners,np.full(4,camera.surface_z_m+camera.cube_side_m)]).round().astype(np.int32);cv2.polylines(out,[uv],True,(0,255,0),2)
    cv2.putText(out,f'x={d.xyz[0]:.3f} y={d.xyz[1]:.3f} yaw={np.degrees(d.yaw):.1f} deg',(10,25),cv2.FONT_HERSHEY_SIMPLEX,.55,(255,255,255),2)
    return out

def main():
    p=argparse.ArgumentParser();p.add_argument('--model');p.add_argument('--backend',choices=('auto','yolo','hsv'));p.add_argument('--calibration',required=True);p.add_argument('--settings',default=str(DEFAULT_SETTINGS));p.add_argument('--image',required=True);p.add_argument('--output',default='detection.png');p.add_argument('--device',default='cpu');a=p.parse_args()
    cam=Camera.load(a.calibration);d=Detector(a.model,cam,json.loads(Path(a.settings).read_text(encoding='utf-8')),a.device,a.backend);img=cv2.imread(a.image)
    if img is None:raise FileNotFoundError(a.image)
    det=d.detect(img);print('NO VALID CUBE' if det is None else dict(xyz=det.xyz.tolist(),yaw_rad=det.yaw,confidence=det.confidence))
    if not cv2.imwrite(a.output,overlay(img,det,cam)): raise OSError('failed to write output')
if __name__=='__main__':main()
