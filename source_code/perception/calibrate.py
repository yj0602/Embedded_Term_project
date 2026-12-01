"""Calibrate intrinsics from photos, extrinsics from surveyed board points, validate independently."""
import argparse,glob,json
from pathlib import Path
import cv2
import numpy as np
from .vision import Camera


def load_points(path):
    # CSV header: u,v,x,y,z; world coordinates are meters in base_link.
    if Path(path).read_text(encoding='utf-8-sig').splitlines()[0].strip() != 'u,v,x,y,z':raise ValueError('expected header u,v,x,y,z')
    a=np.loadtxt(path,delimiter=',',skiprows=1,ndmin=2,encoding='utf-8-sig')
    if a.shape[1]!=5 or len(a)<4 or not np.isfinite(a).all(): raise ValueError('expected >=4 finite u,v,x,y,z rows')
    if len(np.unique(a[:,2:],axis=0))!=len(a) or np.linalg.matrix_rank(a[:,2:]-a[:,2:].mean(0))<2:raise ValueError('duplicate or collinear points')
    # OpenCV solvePnP requires contiguous point vectors; CSV column slices are not.
    return np.ascontiguousarray(a[:,:2]),np.ascontiguousarray(a[:,2:])

def main():
    p=argparse.ArgumentParser();sub=p.add_subparsers(dest='mode',required=True)
    q=sub.add_parser('intrinsics');q.add_argument('--images',required=True);q.add_argument('--cols',type=int,required=True);q.add_argument('--rows',type=int,required=True);q.add_argument('--square',type=float,required=True);q.add_argument('--out',required=True)
    q=sub.add_parser('extrinsics');q.add_argument('--intrinsics',required=True);q.add_argument('--points',required=True);q.add_argument('--validation',required=True);q.add_argument('--out',required=True);q.add_argument('--surface-z-m',type=float,required=True);a=p.parse_args()
    if a.mode=='intrinsics':
        if min(a.cols,a.rows)<2 or not np.isfinite(a.square) or a.square<=0:raise ValueError('invalid checkerboard specification')
        obj=np.zeros((a.cols*a.rows,3),np.float32);obj[:,:2]=np.mgrid[0:a.cols,0:a.rows].T.reshape(-1,2)*a.square
        objects=[];images=[];size=None
        for name in sorted(glob.glob(a.images)):
            im=cv2.imread(name,0)
            if im is None:continue
            sz=im.shape[::-1]
            if size is not None and size!=sz:raise ValueError('mixed image sizes')
            size=sz;ok,c=cv2.findChessboardCorners(im,(a.cols,a.rows))
            if ok:objects.append(obj.copy());images.append(cv2.cornerSubPix(im,c,(11,11),(-1,-1),(cv2.TERM_CRITERIA_EPS+cv2.TERM_CRITERIA_MAX_ITER,40,.001)))
        if len(images)<10:raise ValueError('need at least 10 successful distinct checkerboard views')
        rms,K,d,_,_=cv2.calibrateCamera(objects,images,size,None,None);result=dict(K=K.tolist(),dist=d.ravel().tolist(),width=size[0],height=size[1],rms_px=rms,views=len(images))
    else:
        intr=json.loads(Path(a.intrinsics).read_text(encoding='utf-8'));K=np.asarray(intr['K'],float);dist=np.asarray(intr['dist'],float);uv,xyz=load_points(a.points)
        if len(uv)<6:raise ValueError('use at least 6 measured board points')
        ok,r,t=cv2.solvePnP(xyz,uv,K,dist,flags=cv2.SOLVEPNP_ITERATIVE)
        if not ok:raise RuntimeError('PnP failed')
        R,_=cv2.Rodrigues(r);cam=Camera(K,dist,R,t,intr['width'],intr['height'],a.surface_z_m);origin=-R.T@t.ravel()
        if origin[2]<=a.surface_z_m+.025:raise ValueError('camera pose below table')
        if np.any((xyz@R.T+t.ravel())[:,2]<=0):raise ValueError('points behind camera')
        vuv,vxyz=load_points(a.validation)
        if any(np.linalg.norm(p-xyz,axis=1).min()<.001 for p in vxyz):raise ValueError('validation points must be independent of calibration points')
        pred=np.vstack([cam.world_at_z([u],w[2])[0] for u,w in zip(vuv,vxyz)])
        err=np.linalg.norm(pred-vxyz,axis=1)*1000;reproj=np.linalg.norm(cam.project(xyz)-uv,axis=1)
        result=dict(frame_id='base_link',surface_z_m=a.surface_z_m,cube_side_m=.025,K=K.tolist(),dist=dist.ravel().tolist(),R=R.tolist(),t=t.ravel().tolist(),width=cam.width,height=cam.height,reprojection_rms_px=float(np.sqrt(np.mean(reproj**2))),validation_mean_mm=float(err.mean()),validation_max_mm=float(err.max()),validation_count=len(err),validated=bool(err.max()<=5 and np.sqrt(np.mean(reproj**2))<=2))
    if Path(a.out).exists():raise FileExistsError('use a new output path to preserve calibration')
    Path(a.out).parent.mkdir(parents=True,exist_ok=True);Path(a.out).write_text(json.dumps(result,indent=2,allow_nan=False));print(result)
    if result.get('validated') is False:raise SystemExit('calibration failed acceptance; not deployable')
if __name__=='__main__':main()
