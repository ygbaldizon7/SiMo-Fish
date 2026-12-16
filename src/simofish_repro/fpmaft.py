"""FP-MAFT implementation used for fixed-population multi-object tracking.
GPU inference requires the optional dependencies documented in docs/INFERENCE.md.
"""
from __future__ import annotations
import os, sys, gc, json, time, math, pickle, hashlib, shutil, subprocess
from pathlib import Path
from dataclasses import dataclass, field
from collections import deque, defaultdict
import numpy as np
import pandas as pd
import cv2
import torch
from scipy.optimize import linear_sum_assignment

@dataclass
class Detection:
    det_index:int; cx:float; cy:float; bbox:tuple; full_mask:np.ndarray; small_mask:np.ndarray
    area:float; orientation:float; confidence:float; appearance:np.ndarray; source:str='YOLO'


@dataclass
class Track:
    track_id:int; cx:float; cy:float; vx:float; vy:float; last_obs_frame:int
    bbox:tuple; full_mask:np.ndarray; small_mask:np.ndarray; area:float; orientation:float
    confidence:float; appearance:np.ndarray; kx:np.ndarray; kP:np.ndarray
    hits:int=1; age:int=1; lost:int=0; state:str='confirmed'; last_source:str='YOLO'


@dataclass
class Candidate:
    candidate_id:int; cx:float; cy:float; vx:float; vy:float; bbox:tuple
    full_mask:np.ndarray; small_mask:np.ndarray; area:float; orientation:float
    confidence:float; appearance:np.ndarray; hits:int=1; consecutive_hits:int=1; gap:int=0; age:int=1


@dataclass
class MemoryEpisode:
    episode_id:int; track_ids:tuple; seed_frame:int; end_frame:int; reason:str; seed_areas:dict
    predictions:dict=field(default_factory=dict); separated_streak:int=0; active:bool=True
    actual_release_frame:int|None=None; sam2_runtime_s:float=0.0


def mask_iou(a,b):
    if a is None or b is None: return 0.0
    inter=np.logical_and(a,b).sum(); union=np.logical_or(a,b).sum()
    return float(inter/union) if union else 0.0


def bbox_iou(a,b):
    ax1,ay1,ax2,ay2=a; bx1,by1,bx2,by2=b
    ix1=max(ax1,bx1); iy1=max(ay1,by1); ix2=min(ax2,bx2); iy2=min(ay2,by2)
    iw=max(0.0,ix2-ix1); ih=max(0.0,iy2-iy1); inter=iw*ih
    aa=max(0.0,ax2-ax1)*max(0.0,ay2-ay1); bb=max(0.0,bx2-bx1)*max(0.0,by2-by1)
    u=aa+bb-inter
    return inter/u if u>0 else 0.0


def bbox_long_side(b):
    return max(float(b[2]-b[0]),float(b[3]-b[1]),1.0)


def bbox_center(b):
    return ((b[0]+b[2])*0.5,(b[1]+b[3])*0.5)


def point_in_bbox(x,y,b):
    return b[0]<=x<=b[2] and b[1]<=y<=b[3]


def expanded_union_bbox(bboxes, expansion, width, height):
    x1=min(b[0] for b in bboxes); y1=min(b[1] for b in bboxes)
    x2=max(b[2] for b in bboxes); y2=max(b[3] for b in bboxes)
    w=x2-x1; h=y2-y1
    return (max(0.,x1-expansion*w),max(0.,y1-expansion*h),min(float(width),x2+expansion*w),min(float(height),y2+expansion*h))


def smooth_axial(a,b,beta):
    if not np.isfinite(a): return float(b)
    if not np.isfinite(b): return float(a)
    x=beta*math.cos(2*a)+(1-beta)*math.cos(2*b); y=beta*math.sin(2*a)+(1-beta)*math.sin(2*b)
    return float((0.5*math.atan2(y,x))%math.pi)


def resize_bool_mask(mask,scale):
    h,w=mask.shape; sh=max(1,int(round(h*scale))); sw=max(1,int(round(w*scale)))
    return cv2.resize(mask.astype(np.uint8),(sw,sh),interpolation=cv2.INTER_NEAREST).astype(bool)


def shift_small(mask,dx,dy,scale):
    h,w=mask.shape; M=np.float32([[1,0,dx*scale],[0,1,dy*scale]])
    return cv2.warpAffine(mask.astype(np.uint8),M,(w,h),flags=cv2.INTER_NEAREST,borderMode=cv2.BORDER_CONSTANT,borderValue=0).astype(bool)


def geometry_from_mask(mask):
    ys,xs=np.nonzero(mask)
    if len(xs)<3: return None
    cx=float(xs.mean()); cy=float(ys.mean()); area=float(len(xs))
    q=np.column_stack([xs-cx,ys-cy]).astype(float); vals,vecs=np.linalg.eigh(np.cov(q,rowvar=False)); p=vecs[:,np.argmax(vals)]
    theta=float(math.atan2(p[1],p[0])%math.pi)
    return dict(cx=cx,cy=cy,area=area,orientation=theta,bbox=(float(xs.min()),float(ys.min()),float(xs.max()+1),float(ys.max()+1)))


def polygon_geometry(pts):
    pts=np.asarray(pts,dtype=np.float64)
    if len(pts)<3: return None
    x=pts[:,0]; y=pts[:,1]; cross=x*np.roll(y,-1)-np.roll(x,-1)*y; A=.5*cross.sum()
    if abs(A)<1e-9: cx=float(x.mean()); cy=float(y.mean()); area=0.
    else:
        cx=float(((x+np.roll(x,-1))*cross).sum()/(6*A)); cy=float(((y+np.roll(y,-1))*cross).sum()/(6*A)); area=abs(float(A))
    q=pts-np.array([cx,cy]); vals,vecs=np.linalg.eigh(np.cov(q,rowvar=False)); p=vecs[:,np.argmax(vals)]
    return dict(cx=cx,cy=cy,area=area,orientation=float(math.atan2(p[1],p[0])%math.pi))


def appearance_hist(frame,mask,bins=16):
    if mask.sum()==0: return np.zeros(bins*bins,dtype=np.float32)
    hsv=cv2.cvtColor(frame,cv2.COLOR_BGR2HSV); h=cv2.calcHist([hsv],[0,1],(mask.astype(np.uint8)*255),[bins,bins],[0,180,0,256]).flatten().astype(np.float32)
    n=float(np.linalg.norm(h)); return h/n if n>1e-12 else h


def detections_from_yolo(frame,result,cfg):
    if result.boxes is None or result.masks is None or len(result.boxes)==0: return []
    boxes=result.boxes.xyxy.detach().cpu().numpy(); confs=result.boxes.conf.detach().cpu().numpy(); polygons=result.masks.xy
    out=[]; n=min(len(boxes),len(confs),len(polygons))
    for i in range(n):
        pts=np.asarray(polygons[i],dtype=np.float32)
        g=polygon_geometry(pts)
        if g is None: continue
        m=np.zeros(frame.shape[:2],dtype=np.uint8); cv2.fillPoly(m,[np.round(pts).astype(np.int32)],1); m=m.astype(bool)
        out.append(Detection(i,g['cx'],g['cy'],tuple(map(float,boxes[i])),m,resize_bool_mask(m,cfg['small_mask_scale']),g['area'],g['orientation'],float(confs[i]),appearance_hist(frame,m),'YOLO'))
    return out


def detection_from_memory(frame,mask,cfg):
    g=geometry_from_mask(mask)
    if g is None: return None
    return Detection(-1,g['cx'],g['cy'],g['bbox'],mask.copy(),resize_bool_mask(mask,cfg['small_mask_scale']),g['area'],g['orientation'],1.0,appearance_hist(frame,mask),'SAM2_MEMORY')


def hungarian(cost):
    if cost.size==0: return []
    safe=cost.copy(); safe[~np.isfinite(safe)]=1e6; rr,cc=linear_sum_assignment(safe)
    return [(int(i),int(j)) for i,j in zip(rr,cc) if np.isfinite(cost[i,j])]


class KalmanCV:
    def __init__(self,cfg):
        self.F=np.array([[1,0,1,0],[0,1,0,1],[0,0,1,0],[0,0,0,1]],float)
        self.H=np.array([[1,0,0,0],[0,1,0,0]],float); self.I=np.eye(4)
        s=cfg['kalman_process_accel_sigma_px']; q=s*s
        self.Q=q*np.array([[.25,0,.5,0],[0,.25,0,.5],[.5,0,1,0],[0,.5,0,1]],float)
        r=cfg['kalman_measurement_sigma_px']; self.R=r*r*np.eye(2); self.cfg=cfg
    def init(self,cx,cy,vx=0,vy=0):
        sp=self.cfg['kalman_init_pos_sigma_px']; sv=self.cfg['kalman_init_vel_sigma_px']
        return np.array([cx,cy,vx,vy],float),np.diag([sp*sp,sp*sp,sv*sv,sv*sv]).astype(float)
    def predict(self,x,P): return self.F@x,self.F@P@self.F.T+self.Q
    def update(self,x,P,z):
        y=np.asarray(z,float)-self.H@x; S=self.H@P@self.H.T+self.R; K=P@self.H.T@np.linalg.inv(S); xu=x+K@y; A=self.I-K@self.H
        return xu,A@P@A.T+K@self.R@K.T
    def S(self,P): return self.H@P@self.H.T+self.R


def pairwise_active_cost(tracks,dets,cfg,device,mode):
    if not tracks or not dets: return np.empty((len(tracks),len(dets))),{}
    if mode=='primary': lim=cfg['primary_motion_px']; maxc=cfg['primary_max_cost']; w=cfg['primary_weights']
    else: lim=cfg['secondary_motion_px']; maxc=cfg['secondary_max_cost']; w=cfg['secondary_weights']
    T=len(tracks); D=len(dets)
    tp=torch.tensor([[t.cx,t.cy] for t in tracks],device=device); tv=torch.tensor([[t.vx,t.vy] for t in tracks],device=device); dp=torch.tensor([[d.cx,d.cy] for d in dets],device=device)
    residual=torch.cdist(tp+tv,dp); dpos=(residual/lim).clamp(0,1)
    A=torch.tensor(np.stack([shift_small(t.small_mask,t.vx,t.vy,cfg['small_mask_scale']) for t in tracks]).astype(np.float32),device=device).flatten(1)
    B=torch.tensor(np.stack([d.small_mask for d in dets]).astype(np.float32),device=device).flatten(1); inter=A@B.T; union=(A.sum(1,keepdim=True)+B.sum(1,keepdim=True).T-inter).clamp_min(1e-6); piou=inter/union; dmask=1-piou
    ov=dp[None]-tp[:,None]; pv=tv[:,None].expand(-1,D,-1); os=torch.linalg.norm(ov,dim=2); ps=torch.linalg.norm(pv,dim=2); cos=((ov*pv).sum(2)/(os*ps).clamp_min(1e-6)).clamp(-1,1); ddir=(1-cos)/2; ddir=torch.where(ps<.5,torch.zeros_like(ddir),ddir); dsp=(torch.abs(os-ps)/ps.clamp_min(2.)).clamp(0,1); dvel=.6*ddir+.4*dsp
    ta=torch.tensor([t.orientation for t in tracks],device=device)[:,None]; da=torch.tensor([d.orientation for d in dets],device=device)[None]; dtheta=torch.nan_to_num((1-torch.cos(2*(ta-da)))/2,nan=.5).clamp(0,1)
    AA=torch.tensor(np.asarray([t.appearance for t in tracks]),device=device); BB=torch.tensor(np.asarray([d.appearance for d in dets]),device=device); AA=AA/torch.linalg.norm(AA,dim=1,keepdim=True).clamp_min(1e-8); BB=BB/torch.linalg.norm(BB,dim=1,keepdim=True).clamp_min(1e-8); dapp=(1-(AA@BB.T).clamp(-1,1)).clamp(0,2)
    C=w['position']*dpos+w['mask']*dmask+w['velocity']*dvel+w['orientation']*dtheta+w['appearance']*dapp; feasible=(residual<=lim)&(C<=maxc); C=torch.where(feasible,C,torch.full_like(C,float('inf')))
    return C.detach().cpu().numpy(),dict(motion_residual_px=residual.detach().cpu().numpy(),d_pos=dpos.detach().cpu().numpy(),d_mask=dmask.detach().cpu().numpy(),d_vel=dvel.detach().cpu().numpy(),d_theta=dtheta.detach().cpu().numpy(),d_app=dapp.detach().cpu().numpy(),pred_iou=piou.detach().cpu().numpy())


def pairwise_lost_cost(tracks,dets,cfg,device,kf):
    if not tracks or not dets: return np.empty((len(tracks),len(dets))),{}
    pred=np.asarray([[t.kx[0],t.kx[1]] for t in tracks],np.float32); obs=np.asarray([[d.cx,d.cy] for d in dets],np.float32)
    pg=torch.tensor(pred,device=device); og=torch.tensor(obs,device=device); diff=og[None]-pg[:,None]; eu=torch.linalg.norm(diff,dim=2)
    Sinv=torch.tensor(np.stack([np.linalg.inv(kf.S(t.kP)) for t in tracks]),dtype=torch.float32,device=device); d2=torch.einsum('tdi,tij,tdj->td',diff,Sinv,diff).clamp_min(0); dpos=torch.sqrt(d2/cfg['lost_gate_d2']).clamp(0,1)
    A=torch.tensor(np.stack([shift_small(t.small_mask,t.kx[0]-t.cx,t.kx[1]-t.cy,cfg['small_mask_scale']) for t in tracks]).astype(np.float32),device=device).flatten(1); B=torch.tensor(np.stack([d.small_mask for d in dets]).astype(np.float32),device=device).flatten(1); inter=A@B.T; union=(A.sum(1,keepdim=True)+B.sum(1,keepdim=True).T-inter).clamp_min(1e-6); piou=inter/union; dmask=1-piou
    last=torch.tensor([[t.cx,t.cy] for t in tracks],device=device); dt=torch.tensor([max(1,t.lost+1) for t in tracks],device=device)[:,None,None]; ov=(og[None]-last[:,None])/dt; pv=torch.tensor([[t.kx[2],t.kx[3]] for t in tracks],device=device)[:,None].expand(-1,len(dets),-1); os=torch.linalg.norm(ov,dim=2); ps=torch.linalg.norm(pv,dim=2); cos=((ov*pv).sum(2)/(os*ps).clamp_min(1e-6)).clamp(-1,1); ddir=(1-cos)/2; ddir=torch.where(ps<.5,torch.zeros_like(ddir),ddir); dsp=(torch.abs(os-ps)/ps.clamp_min(2.)).clamp(0,1); dvel=.6*ddir+.4*dsp
    ta=torch.tensor([t.orientation for t in tracks],device=device)[:,None]; da=torch.tensor([d.orientation for d in dets],device=device)[None]; dtheta=torch.nan_to_num((1-torch.cos(2*(ta-da)))/2,nan=.5).clamp(0,1)
    AA=torch.tensor(np.asarray([t.appearance for t in tracks]),device=device); BB=torch.tensor(np.asarray([d.appearance for d in dets]),device=device); AA=AA/torch.linalg.norm(AA,dim=1,keepdim=True).clamp_min(1e-8); BB=BB/torch.linalg.norm(BB,dim=1,keepdim=True).clamp_min(1e-8); dapp=(1-(AA@BB.T).clamp(-1,1)).clamp(0,2)
    w=cfg['lost_weights']; C=w['position']*dpos+w['mask']*dmask+w['velocity']*dvel+w['orientation']*dtheta+w['appearance']*dapp; feasible=(d2<=cfg['lost_gate_d2'])&(eu<=cfg['lost_abs_motion_cap_px'])&(C<=cfg['lost_max_cost']); C=torch.where(feasible,C,torch.full_like(C,float('inf')))
    return C.detach().cpu().numpy(),dict(motion_residual_px=eu.detach().cpu().numpy(),mahalanobis_d2=d2.detach().cpu().numpy(),d_pos=dpos.detach().cpu().numpy(),d_mask=dmask.detach().cpu().numpy(),d_vel=dvel.detach().cpu().numpy(),d_theta=dtheta.detach().cpu().numpy(),d_app=dapp.detach().cpu().numpy(),pred_iou=piou.detach().cpu().numpy())


def _components(nodes,edges):
    adj={n:set() for n in nodes}
    for a,b in edges: adj[a].add(b); adj[b].add(a)
    out=[]; seen=set()
    for n in nodes:
        if n in seen: continue
        stack=[n]; comp=[]
        while stack:
            u=stack.pop()
            if u in seen: continue
            seen.add(u); comp.append(u); stack.extend(adj[u]-seen)
        out.append(comp)
    return out


def pack_mask(mask): return np.packbits(mask.astype(np.uint8),axis=1)


def unpack_mask(packed,width): return np.unpackbits(packed,axis=1)[:,:width].astype(bool)


class OcclusionMemory:
    """
    MAFT hierarchical-recovery memory manager.

    Hierarchy
    ---------
    Level 0:
        Normal MAFT association.

    Level 1:
        Predictive Bridge handled by MAFTMemoryTracker.

    Level 2:
        SAM2 temporal mask memory.

    Geometric overlap/proximity only creates an interaction
    risk state. SAM2 is activated only after:

      A) persistent association failure for the configured
         number of consecutive frames, OR

      B) an immediate severe merge:
         ROI detection-count drop AND >=2 failed active tracks.

    This prevents one-frame association noise from activating
    an expensive foundation model.
    """

    def __init__(
        self,
        predictor,
        state,
        cfg,
        width,
        height,
        n_frames,
        amp_dtype
    ):
        self.predictor = predictor
        self.state = state
        self.cfg = cfg

        self.width = int(width)
        self.height = int(height)
        self.n_frames = int(n_frames)
        self.amp_dtype = amp_dtype

        self.episodes = []
        self.next_id = 1
        self.event_log = []

        self.pair_cooldown_until = {}

    # --------------------------------------------------------
    # Generic helpers
    # --------------------------------------------------------
    @staticmethod
    def _pairs(ids):
        ids = sorted(
            map(int, ids)
        )

        return [
            (ids[i], ids[j])
            for i in range(len(ids))
            for j in range(i+1, len(ids))
        ]

    def active_ids(
        self,
        frame_idx
    ):
        ids = set()

        for ep in self.episodes:
            if (
                ep.active
                and
                ep.seed_frame < frame_idx <= ep.end_frame
            ):
                ids.update(
                    ep.track_ids
                )

        return ids

    def active_episode_count(
        self
    ):
        return sum(
            ep.active
            for ep in self.episodes
        )

    def _in_cooldown(
        self,
        ids,
        frame_idx
    ):
        return any(
            self.pair_cooldown_until.get(
                pair,
                -1
            ) >= frame_idx
            for pair in self._pairs(ids)
        )

    def _set_cooldown(
        self,
        ids,
        frame_idx,
        frames
    ):
        until = (
            int(frame_idx)
            + int(frames)
        )

        for pair in self._pairs(ids):
            self.pair_cooldown_until[
                pair
            ] = until

    def _finish_episode(
        self,
        ep,
        frame_idx,
        event_name
    ):
        ep.active = False
        ep.actual_release_frame = int(
            frame_idx
        )

        ep.predictions.clear()

        if (
            event_name
            == "MEMORY_RELEASE_SEPARATED"
        ):
            cooldown = self.cfg[
                "memory_cooldown_frames"
            ]

        elif (
            event_name
            == "MEMORY_RELEASE_HORIZON"
        ):
            cooldown = self.cfg[
                "memory_horizon_retry_delay_frames"
            ]

        else:
            cooldown = self.cfg[
                "memory_abort_retry_delay_frames"
            ]

        self._set_cooldown(
            ep.track_ids,
            frame_idx,
            cooldown
        )

        self.event_log.append({
            "episode_id":
                ep.episode_id,

            "event":
                event_name,

            "frame":
                int(frame_idx),

            "track_ids":
                ",".join(
                    map(
                        str,
                        ep.track_ids
                    )
                ),

            "cooldown_frames":
                int(cooldown),
        })

    # ========================================================
    # LEVEL 0 -> RISK STATE
    # ========================================================
    def risk_groups(
        self,
        active_tracks,
        detections,
        excluded_track_ids,
        frame_idx
    ):
        """
        Strong interaction detector.

        IMPORTANT:
        A risk group does not activate SAM2 by itself.
        """

        tracks = [
            t
            for t in active_tracks
            if (
                t.track_id
                not in excluded_track_ids
            )
        ]

        if len(tracks) < 2:
            return []

        track_map = {
            t.track_id:t
            for t in tracks
        }

        nodes = list(
            track_map.keys()
        )

        edges = []
        pair_stats = {}

        for i in range(
            len(tracks)
        ):
            for j in range(
                i+1,
                len(tracks)
            ):
                a = tracks[i]
                b = tracks[j]

                biou = bbox_iou(
                    a.bbox,
                    b.bbox
                )

                ac = bbox_center(
                    a.bbox
                )

                bc = bbox_center(
                    b.bbox
                )

                center_dist = math.hypot(
                    ac[0]-bc[0],
                    ac[1]-bc[1]
                )

                body_scale = 0.5*(
                    bbox_long_side(
                        a.bbox
                    )
                    +
                    bbox_long_side(
                        b.bbox
                    )
                )

                norm_dist = (
                    center_dist
                    /
                    max(
                        body_scale,
                        1.0
                    )
                )

                key = (
                    int(a.track_id),
                    int(b.track_id)
                )

                pair_stats[
                    key
                ] = {
                    "bbox_iou":
                        float(biou),

                    "norm_dist":
                        float(norm_dist),
                }

                strong_interaction = (
                    biou
                    >= self.cfg[
                        "risk_bbox_iou"
                    ]
                    or
                    norm_dist
                    <= self.cfg[
                        "risk_center_scale"
                    ]
                )

                if strong_interaction:
                    edges.append(
                        key
                    )

        groups = []

        for comp in _components(
            nodes,
            edges
        ):
            if len(comp) < 2:
                continue

            if (
                len(comp)
                >
                self.cfg[
                    "risk_max_cluster_size"
                ]
            ):
                self.event_log.append({
                    "episode_id":
                        -1,

                    "event":
                        "RISK_SKIPPED_LARGE_CLUSTER",

                    "frame":
                        int(frame_idx),

                    "track_ids":
                        ",".join(
                            map(
                                str,
                                sorted(comp)
                            )
                        ),

                    "cluster_size":
                        int(len(comp))
                })

                continue

            comp = sorted(
                map(int, comp)
            )

            group_tracks = [
                track_map[tid]
                for tid in comp
            ]

            roi = expanded_union_bbox(
                [
                    t.bbox
                    for t in group_tracks
                ],
                self.cfg[
                    "risk_roi_expand"
                ],
                self.width,
                self.height
            )

            roi_dets = [
                d
                for d in detections
                if point_in_bbox(
                    d.cx,
                    d.cy,
                    roi
                )
            ]

            max_iou = 0.0
            min_norm_dist = np.inf

            for ia in range(
                len(comp)
            ):
                for ib in range(
                    ia+1,
                    len(comp)
                ):
                    key = (
                        comp[ia],
                        comp[ib]
                    )

                    rev = (
                        comp[ib],
                        comp[ia]
                    )

                    st = pair_stats.get(
                        key,
                        pair_stats.get(
                            rev,
                            {
                                "bbox_iou":
                                    0.0,

                                "norm_dist":
                                    np.inf
                            }
                        )
                    )

                    max_iou = max(
                        max_iou,
                        st[
                            "bbox_iou"
                        ]
                    )

                    min_norm_dist = min(
                        min_norm_dist,
                        st[
                            "norm_dist"
                        ]
                    )

            group = {
                "track_ids":
                    comp,

                "roi":
                    roi,

                "roi_detection_count":
                    int(
                        len(roi_dets)
                    ),

                "max_pair_bbox_iou":
                    float(max_iou),

                "min_pair_norm_dist":
                    float(min_norm_dist),
            }

            groups.append(
                group
            )

            self.event_log.append({
                "episode_id":
                    -1,

                "event":
                    "INTERACTION_RISK_STATE",

                "frame":
                    int(frame_idx),

                "track_ids":
                    ",".join(
                        map(
                            str,
                            comp
                        )
                    ),

                "roi_detection_count":
                    int(
                        len(roi_dets)
                    ),

                "max_pair_bbox_iou":
                    float(max_iou),

                "min_pair_norm_dist":
                    float(min_norm_dist),
            })

        return groups

    # ========================================================
    # LEVEL 1 -> LEVEL 2 ESCALATION
    # ========================================================
    def escalation_triggers(
        self,
        risk_groups,
        failed_active_ids,
        failure_streak,
        frame_idx
    ):
        """
        SAM2 escalation criteria:

        Persistent:
          >= bridge_escalation_streak consecutive failed frames
          for at least one track in an interaction-risk group.

        Immediate:
          ROI detection count < tracks in group
          AND at least bridge_immediate_failed_tracks active
          tracks fail association in that group.
        """

        failed_active_ids = set(
            map(
                int,
                failed_active_ids
            )
        )

        candidates = []

        for group in risk_groups:
            ids = group[
                "track_ids"
            ]

            failed = [
                tid
                for tid in ids
                if tid
                in failed_active_ids
            ]

            if not failed:
                self.event_log.append({
                    "episode_id":
                        -1,

                    "event":
                        "RISK_RESOLVED_BY_MAFT",

                    "frame":
                        int(frame_idx),

                    "track_ids":
                        ",".join(
                            map(
                                str,
                                ids
                            )
                        ),
                })

                continue

            count_drop = (
                group[
                    "roi_detection_count"
                ]
                < len(ids)
            )

            max_streak = max(
                [
                    int(
                        failure_streak.get(
                            tid,
                            0
                        )
                    )
                    for tid in failed
                ],
                default=0
            )

            persistent_failure = (
                max_streak
                >=
                self.cfg[
                    "bridge_escalation_streak"
                ]
            )

            immediate_merge = (
                count_drop
                and
                len(failed)
                >=
                self.cfg[
                    "bridge_immediate_failed_tracks"
                ]
            )

            if not (
                persistent_failure
                or
                immediate_merge
            ):
                self.event_log.append({
                    "episode_id":
                        -1,

                    "event":
                        "BRIDGE_HOLDS_MEMORY_ESCALATION",

                    "frame":
                        int(frame_idx),

                    "track_ids":
                        ",".join(
                            map(
                                str,
                                ids
                            )
                        ),

                    "failed_track_ids":
                        ",".join(
                            map(
                                str,
                                failed
                            )
                        ),

                    "max_failure_streak":
                        int(max_streak),

                    "count_drop":
                        int(count_drop),
                })

                continue

            if self._in_cooldown(
                ids,
                frame_idx
            ):
                self.event_log.append({
                    "episode_id":
                        -1,

                    "event":
                        "MEMORY_ESCALATION_SUPPRESSED_COOLDOWN",

                    "frame":
                        int(frame_idx),

                    "track_ids":
                        ",".join(
                            map(
                                str,
                                ids
                            )
                        ),

                    "failed_track_ids":
                        ",".join(
                            map(
                                str,
                                failed
                            )
                        ),
                })

                continue

            reason = []

            if persistent_failure:
                reason.append(
                    (
                        "PERSISTENT_ASSOC_FAIL_"
                        f"{max_streak}"
                    )
                )

            if immediate_merge:
                reason.append(
                    (
                        "IMMEDIATE_MERGE_"
                        f"{group['roi_detection_count']}"
                        f"<{len(ids)}"
                    )
                )

            risk_score = (
                5.0
                * int(
                    persistent_failure
                )
                +
                6.0
                * int(
                    immediate_merge
                )
                +
                1.5
                * len(failed)
                +
                0.5
                * max_streak
                +
                float(
                    group[
                        "max_pair_bbox_iou"
                    ]
                )
            )

            candidates.append({
                **group,

                "failed_track_ids":
                    failed,

                "persistent_failure":
                    bool(
                        persistent_failure
                    ),

                "immediate_merge":
                    bool(
                        immediate_merge
                    ),

                "max_failure_streak":
                    int(max_streak),

                "reason":
                    "+".join(
                        reason
                    ),

                "risk_score":
                    float(
                        risk_score
                    ),
            })

        candidates.sort(
            key=lambda x:
                x[
                    "risk_score"
                ],
            reverse=True
        )

        capacity = max(
            0,
            int(
                self.cfg[
                    "memory_max_active_episodes"
                ]
            )
            -
            self.active_episode_count()
        )

        max_new = min(
            capacity,
            int(
                self.cfg[
                    "memory_max_new_per_frame"
                ]
            )
        )

        selected = candidates[
            :max_new
        ]

        for trig in candidates[
            max_new:
        ]:
            self.event_log.append({
                "episode_id":
                    -1,

                "event":
                    "MEMORY_ESCALATION_SUPPRESSED_CAPACITY",

                "frame":
                    int(frame_idx),

                "track_ids":
                    ",".join(
                        map(
                            str,
                            trig[
                                "track_ids"
                            ]
                        )
                    ),

                "failed_track_ids":
                    ",".join(
                        map(
                            str,
                            trig[
                                "failed_track_ids"
                            ]
                        )
                    ),

                "risk_score":
                    float(
                        trig[
                            "risk_score"
                        ]
                    ),
            })

        return selected

    # ========================================================
    # SAM2 EPISODE
    # ========================================================
    def start(
        self,
        trigger,
        seed_snapshot,
        seed_frame
    ):
        ids = tuple(
            trigger[
                "track_ids"
            ]
        )

        if not all(
            tid in seed_snapshot
            for tid in ids
        ):
            return None

        horizon = min(
            int(
                self.cfg[
                    "memory_horizon_frames"
                ]
            ),
            self.n_frames
            - 1
            - int(seed_frame)
        )

        if horizon <= 0:
            return None

        self.predictor.reset_state(
            self.state
        )

        with (
            torch.inference_mode(),
            torch.autocast(
                "cuda",
                dtype=
                    self.amp_dtype
            )
        ):
            for tid in ids:
                self.predictor.add_new_mask(
                    inference_state=
                        self.state,

                    frame_idx=
                        int(seed_frame),

                    obj_id=
                        int(tid),

                    mask=
                        seed_snapshot[
                            tid
                        ][
                            "full_mask"
                        ]
                )

            predictions = {}

            t0 = time.perf_counter()

            for (
                out_frame_idx,
                out_obj_ids,
                out_logits
            ) in self.predictor.propagate_in_video(
                self.state,

                start_frame_idx=
                    int(seed_frame),

                max_frame_num_to_track=
                    int(horizon),

                reverse=False
            ):
                logits = (
                    out_logits[
                        :,0
                    ]
                )

                max_logits,winner = (
                    torch.max(
                        logits,
                        dim=0
                    )
                )

                positive = (
                    max_logits
                    > 0.0
                )

                frame_pred = {}

                for local_idx,obj_id in enumerate(
                    out_obj_ids
                ):
                    mask = (
                        (
                            winner
                            == local_idx
                        )
                        &
                        positive
                    ).detach().cpu().numpy()

                    frame_pred[
                        int(obj_id)
                    ] = pack_mask(
                        mask
                    )

                predictions[
                    int(
                        out_frame_idx
                    )
                ] = frame_pred

            sam_runtime = (
                time.perf_counter()
                - t0
            )

        self.predictor.reset_state(
            self.state
        )

        gc.collect()

        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        ep = MemoryEpisode(
            episode_id=
                self.next_id,

            track_ids=
                ids,

            seed_frame=
                int(seed_frame),

            end_frame=
                int(
                    min(
                        self.n_frames-1,
                        seed_frame+horizon
                    )
                ),

            reason=
                trigger[
                    "reason"
                ],

            seed_areas={
                tid:
                    float(
                        seed_snapshot[
                            tid
                        ][
                            "area"
                        ]
                    )
                for tid in ids
            },

            predictions=
                predictions,

            sam2_runtime_s=
                sam_runtime
        )

        self.next_id += 1

        self.episodes.append(
            ep
        )

        self.event_log.append({
            "episode_id":
                ep.episode_id,

            "event":
                "MEMORY_ESCALATION_START",

            "seed_frame":
                ep.seed_frame,

            "scheduled_end_frame":
                ep.end_frame,

            "track_ids":
                ",".join(
                    map(
                        str,
                        ids
                    )
                ),

            "failed_track_ids":
                ",".join(
                    map(
                        str,
                        trigger[
                            "failed_track_ids"
                        ]
                    )
                ),

            "persistent_failure":
                int(
                    trigger[
                        "persistent_failure"
                    ]
                ),

            "immediate_merge":
                int(
                    trigger[
                        "immediate_merge"
                    ]
                ),

            "max_failure_streak":
                int(
                    trigger[
                        "max_failure_streak"
                    ]
                ),

            "roi_detection_count":
                int(
                    trigger[
                        "roi_detection_count"
                    ]
                ),

            "max_pair_bbox_iou":
                float(
                    trigger[
                        "max_pair_bbox_iou"
                    ]
                ),

            "min_pair_norm_dist":
                float(
                    trigger[
                        "min_pair_norm_dist"
                    ]
                ),

            "risk_score":
                float(
                    trigger[
                        "risk_score"
                    ]
                ),

            "sam2_runtime_s":
                float(
                    sam_runtime
                ),
        })

        return ep

    # --------------------------------------------------------
    # Retrieve valid memory masks
    # --------------------------------------------------------
    def masks(
        self,
        ep,
        frame_idx
    ):
        raw = ep.predictions.get(
            int(frame_idx),
            {}
        )

        out = {}

        for tid,packed in raw.items():
            mask = unpack_mask(
                packed,
                self.width
            )

            area = float(
                mask.sum()
            )

            seed_area = max(
                ep.seed_areas.get(
                    tid,
                    area
                ),
                1.0
            )

            ratio = (
                area
                /
                seed_area
            )

            if (
                self.cfg[
                    "memory_min_area_ratio"
                ]
                <= ratio
                <= self.cfg[
                    "memory_max_area_ratio"
                ]
            ):
                out[
                    int(tid)
                ] = mask

        return out

    # --------------------------------------------------------
    # Apply temporal memory
    # --------------------------------------------------------
    def apply(
        self,
        ep,
        frame_idx,
        frame,
        detections,
        available_detection_indices,
        tracker,
        target_track_ids=None,
        evaluate_release=True
    ):
        memory_masks = self.masks(
            ep,
            frame_idx
        )

        by_id = tracker.by_id()

        all_episode_ids = [
            tid
            for tid in ep.track_ids
            if (
                tid in by_id
                and
                tid in memory_masks
            )
        ]

        if not all_episode_ids:
            self._finish_episode(
                ep,
                frame_idx,
                "MEMORY_ABORT_NO_VALID_MASKS"
            )

            return (
                set(),
                set(),
                []
            )

        if target_track_ids is None:
            update_ids = list(
                all_episode_ids
            )
        else:
            target_track_ids = set(
                map(
                    int,
                    target_track_ids
                )
            )

            update_ids = [
                tid
                for tid in all_episode_ids
                if tid
                in target_track_ids
            ]

        all_memory_dets = []

        for tid in all_episode_ids:
            md = detection_from_memory(
                frame,
                memory_masks[
                    tid
                ],
                tracker.cfg
            )

            if md is not None:
                all_memory_dets.append(
                    (
                        tid,
                        md
                    )
                )

        update_memory_dets = [
            (
                tid,
                md
            )
            for tid,md
            in all_memory_dets
            if tid in update_ids
        ]

        available = sorted(
            available_detection_indices
        )

        yolo_dets = [
            detections[i]
            for i in available
        ]

        handled = set()
        consumed = set()
        logs = []

        matched_by_tid = {}

        if (
            update_memory_dets
            and
            yolo_dets
        ):
            C = np.full(
                (
                    len(
                        update_memory_dets
                    ),
                    len(
                        yolo_dets
                    )
                ),
                np.inf,
                dtype=float
            )

            iou_matrix = np.zeros_like(
                C
            )

            center_matrix = np.full_like(
                C,
                np.inf
            )

            for i,(tid,md) in enumerate(
                update_memory_dets
            ):
                for j,d in enumerate(
                    yolo_dets
                ):
                    iou = mask_iou(
                        md.full_mask,
                        d.full_mask
                    )

                    center_dist = math.hypot(
                        md.cx-d.cx,
                        md.cy-d.cy
                    )

                    d_center = min(
                        center_dist
                        /
                        max(
                            bbox_long_side(
                                md.bbox
                            ),
                            1.0
                        ),
                        1.0
                    )

                    cost = (
                        0.70
                        * (
                            1.0-iou
                        )
                        +
                        0.30
                        * d_center
                    )

                    feasible = (
                        iou
                        >= self.cfg[
                            "memory_match_iou"
                        ]
                        or
                        center_dist
                        <= self.cfg[
                            "memory_match_center_px"
                        ]
                    )

                    iou_matrix[
                        i,j
                    ] = iou

                    center_matrix[
                        i,j
                    ] = center_dist

                    if (
                        feasible
                        and
                        cost
                        <= self.cfg[
                            "memory_match_max_cost"
                        ]
                    ):
                        C[
                            i,j
                        ] = cost

            matches = hungarian(
                C
            )

            matched_memory_indices = set()

            for i,j in matches:
                tid,md = (
                    update_memory_dets[
                        i
                    ]
                )

                global_idx = (
                    available[
                        j
                    ]
                )

                yd = detections[
                    global_idx
                ]

                tracker.update_track(
                    by_id[
                        tid
                    ],
                    yd,
                    frame_idx,
                    "SAM2_MEMORY+YOLO"
                )

                handled.add(
                    tid
                )

                consumed.add(
                    global_idx
                )

                matched_memory_indices.add(
                    i
                )

                matched_by_tid[
                    tid
                ] = (
                    yd,
                    float(
                        iou_matrix[
                            i,j
                        ]
                    )
                )

                logs.append({
                    "episode_id":
                        ep.episode_id,

                    "frame":
                        int(frame_idx),

                    "track_id":
                        int(tid),

                    "source":
                        "SAM2_MEMORY+YOLO",

                    "matched_detection":
                        int(global_idx),

                    "memory_yolo_iou":
                        float(
                            iou_matrix[
                                i,j
                            ]
                        ),

                    "memory_yolo_center_px":
                        float(
                            center_matrix[
                                i,j
                            ]
                        ),
                })

            for i,(tid,md) in enumerate(
                update_memory_dets
            ):
                if i in matched_memory_indices:
                    continue

                tracker.update_track(
                    by_id[
                        tid
                    ],
                    md,
                    frame_idx,
                    "SAM2_MEMORY"
                )

                handled.add(
                    tid
                )

                logs.append({
                    "episode_id":
                        ep.episode_id,

                    "frame":
                        int(frame_idx),

                    "track_id":
                        int(tid),

                    "source":
                        "SAM2_MEMORY",

                    "matched_detection":
                        -1,

                    "memory_yolo_iou":
                        np.nan,

                    "memory_yolo_center_px":
                        np.nan,
                })

        elif update_memory_dets:
            for tid,md in update_memory_dets:
                tracker.update_track(
                    by_id[
                        tid
                    ],
                    md,
                    frame_idx,
                    "SAM2_MEMORY"
                )

                handled.add(
                    tid
                )

                logs.append({
                    "episode_id":
                        ep.episode_id,

                    "frame":
                        int(frame_idx),

                    "track_id":
                        int(tid),

                    "source":
                        "SAM2_MEMORY",

                    "matched_detection":
                        -1,

                    "memory_yolo_iou":
                        np.nan,

                    "memory_yolo_center_px":
                        np.nan,
                })

        # Suppress merged/duplicate detections around all masks
        # protected by this episode.
        for global_idx in available:
            if global_idx in consumed:
                continue

            max_iou = max(
                (
                    mask_iou(
                        md.full_mask,
                        detections[
                            global_idx
                        ].full_mask
                    )
                    for _,md
                    in all_memory_dets
                ),
                default=0.0
            )

            if (
                max_iou
                >= self.cfg[
                    "memory_suppress_iou"
                ]
            ):
                consumed.add(
                    global_idx
                )

                logs.append({
                    "episode_id":
                        ep.episode_id,

                    "frame":
                        int(frame_idx),

                    "track_id":
                        -1,

                    "source":
                        "YOLO_SUPPRESSED_IN_MEMORY_ROI",

                    "matched_detection":
                        int(global_idx),

                    "memory_yolo_iou":
                        float(max_iou),

                    "memory_yolo_center_px":
                        np.nan,
                })

        if evaluate_release:
            clean = (
                len(
                    matched_by_tid
                )
                ==
                len(
                    all_memory_dets
                )
            )

            if clean:
                iou_ok = all(
                    iou
                    >= self.cfg[
                        "release_iou"
                    ]
                    for _,iou
                    in matched_by_tid.values()
                )

                boxes = [
                    d.bbox
                    for d,_
                    in matched_by_tid.values()
                ]

                separated = all(
                    bbox_iou(
                        boxes[i],
                        boxes[j]
                    )
                    <= self.cfg[
                        "release_bbox_iou"
                    ]
                    for i in range(
                        len(boxes)
                    )
                    for j in range(
                        i+1,
                        len(boxes)
                    )
                )

                if (
                    iou_ok
                    and
                    separated
                ):
                    ep.separated_streak += 1
                else:
                    ep.separated_streak = 0

            else:
                ep.separated_streak = 0

            if (
                ep.separated_streak
                >= self.cfg[
                    "release_patience"
                ]
            ):
                self._finish_episode(
                    ep,
                    frame_idx,
                    "MEMORY_RELEASE_SEPARATED"
                )

            elif (
                frame_idx
                >= ep.end_frame
            ):
                self._finish_episode(
                    ep,
                    frame_idx,
                    "MEMORY_RELEASE_HORIZON"
                )

        return (
            handled,
            consumed,
            logs
        )


class MAFTMemoryTracker:

    def __init__(
        self,
        cfg,
        device,
        memory
    ):
        self.cfg = cfg
        self.device = device
        self.memory = memory

        self.kf = KalmanCV(
            cfg
        )

        self.tracks = []
        self.candidates = []

        self.next_track_id = 1
        self.next_candidate_id = 1

        # Consecutive active-association failures.
        self.failure_streak = {}

        # Total bridge updates per identity for diagnostics.
        self.bridge_total = {}

    def by_id(self):
        return {
            t.track_id:t
            for t in self.tracks
        }

    def predict_all(self):
        for t in self.tracks:
            t.kx,t.kP = (
                self.kf.predict(
                    t.kx,
                    t.kP
                )
            )

            t.age += 1

    def create_track(
        self,
        c,
        frame_idx
    ):
        kx,kP = self.kf.init(
            c.cx,
            c.cy,
            c.vx,
            c.vy
        )

        t = Track(
            self.next_track_id,
            c.cx,
            c.cy,
            c.vx,
            c.vy,
            int(frame_idx),
            c.bbox,
            c.full_mask.copy(),
            c.small_mask.copy(),
            c.area,
            c.orientation,
            c.confidence,
            c.appearance.copy(),
            kx,
            kP,
            hits=c.hits,
            age=c.age,
            lost=0,
            state="confirmed",
            last_source="YOLO"
        )

        self.next_track_id += 1

        self.tracks.append(
            t
        )

        self.failure_streak[
            t.track_id
        ] = 0

        self.bridge_total[
            t.track_id
        ] = 0

        return t

    def update_track(
        self,
        t,
        d,
        frame_idx,
        source=None
    ):
        dt = max(
            1,
            int(frame_idx)
            -
            int(t.last_obs_frame)
        )

        obs_vx = (
            d.cx-t.cx
        )/dt

        obs_vy = (
            d.cy-t.cy
        )/dt

        alpha = self.cfg[
            "velocity_smoothing"
        ]

        t.vx = (
            alpha*t.vx
            +
            (1-alpha)*obs_vx
        )

        t.vy = (
            alpha*t.vy
            +
            (1-alpha)*obs_vy
        )

        t.kx,t.kP = (
            self.kf.update(
                t.kx,
                t.kP,
                [
                    d.cx,
                    d.cy
                ]
            )
        )

        t.kx[2] = (
            0.75*t.kx[2]
            +
            0.25*t.vx
        )

        t.kx[3] = (
            0.75*t.kx[3]
            +
            0.25*t.vy
        )

        t.cx = d.cx
        t.cy = d.cy

        t.last_obs_frame = int(
            frame_idx
        )

        t.bbox = d.bbox
        t.full_mask = d.full_mask.copy()
        t.small_mask = d.small_mask.copy()
        t.area = d.area

        t.orientation = smooth_axial(
            t.orientation,
            d.orientation,
            self.cfg[
                "orientation_smoothing"
            ]
        )

        beta = self.cfg[
            "appearance_smoothing"
        ]

        t.appearance = (
            beta*t.appearance
            +
            (1-beta)*d.appearance
        )

        norm = float(
            np.linalg.norm(
                t.appearance
            )
        )

        if norm > 1e-12:
            t.appearance /= norm

        t.confidence = d.confidence

        t.hits += 1
        t.lost = 0
        t.state = "confirmed"

        t.last_source = (
            source
            or
            d.source
        )

    # --------------------------------------------------------
    # LEVEL 1 — Predictive Bridge
    # --------------------------------------------------------
    def predictive_bridge(
        self,
        t,
        frame_idx
    ):
        """
        One-frame identity bridge based only on the current
        Kalman prediction and a translated previous mask.

        No pseudo-measurement is injected into the Kalman filter.
        Appearance and axial orientation are kept unchanged.
        """

        old_cx = float(
            t.cx
        )

        old_cy = float(
            t.cy
        )

        pred_cx = float(
            t.kx[0]
        )

        pred_cy = float(
            t.kx[1]
        )

        dx = (
            pred_cx
            -
            old_cx
        )

        dy = (
            pred_cy
            -
            old_cy
        )

        # Shift last available identity mask.
        h,w = t.full_mask.shape

        M = np.float32([
            [1,0,dx],
            [0,1,dy]
        ])

        shifted = cv2.warpAffine(
            t.full_mask.astype(
                np.uint8
            ),
            M,
            (
                w,
                h
            ),
            flags=
                cv2.INTER_NEAREST,
            borderMode=
                cv2.BORDER_CONSTANT,
            borderValue=0
        ).astype(bool)

        # If mask leaves image or collapses, do not bridge.
        if (
            shifted.sum()
            <
            max(
                5,
                int(
                    0.15
                    *
                    max(
                        t.area,
                        1.0
                    )
                )
            )
        ):
            return False

        x1,y1,x2,y2 = (
            t.bbox
        )

        new_bbox = (
            max(
                0.0,
                x1+dx
            ),
            max(
                0.0,
                y1+dy
            ),
            min(
                float(
                    self.memory.width
                ),
                x2+dx
            ),
            min(
                float(
                    self.memory.height
                ),
                y2+dy
            )
        )

        t.cx = pred_cx
        t.cy = pred_cy

        t.vx = float(
            t.kx[2]
        )

        t.vy = float(
            t.kx[3]
        )

        t.bbox = (
            new_bbox
        )

        t.full_mask = (
            shifted
        )

        t.small_mask = (
            resize_bool_mask(
                shifted,
                self.cfg[
                    "small_mask_scale"
                ]
            )
        )

        t.area = float(
            shifted.sum()
        )

        # Do not update Kalman with a synthetic measurement.
        # We do advance last_obs_frame so that the next real
        # measurement compares against the bridged state.
        t.last_obs_frame = int(
            frame_idx
        )

        t.lost = 0
        t.state = "confirmed"

        t.last_source = (
            "PREDICTIVE_BRIDGE"
        )

        t.confidence = max(
            0.0,
            float(
                t.confidence
            )
            *
            self.cfg[
                "bridge_confidence_decay"
            ]
        )

        self.bridge_total[
            t.track_id
        ] = (
            self.bridge_total.get(
                t.track_id,
                0
            )
            + 1
        )

        return True

    # --------------------------------------------------------
    # Association helpers
    # --------------------------------------------------------
    def _associate_active(
        self,
        tracks,
        items,
        mode,
        frame_idx,
        event_name
    ):
        if (
            not tracks
            or
            not items
        ):
            return (
                set(),
                set(),
                [],
                []
            )

        dets = [
            d
            for _,d
            in items
        ]

        C,diag = pairwise_active_cost(
            tracks,
            dets,
            self.cfg,
            self.device,
            mode
        )

        matched_tracks = set()
        matched_dets = set()

        events = []
        accepted = []

        for ti,dj in hungarian(
            C
        ):
            t = tracks[
                ti
            ]

            global_idx,d = (
                items[
                    dj
                ]
            )

            self.update_track(
                t,
                d,
                frame_idx,
                "YOLO"
            )

            matched_tracks.add(
                t.track_id
            )

            matched_dets.add(
                global_idx
            )

            row = {
                "event":
                    event_name,

                "track_id":
                    t.track_id,

                "detection_index":
                    int(
                        global_idx
                    ),

                "cost":
                    float(
                        C[
                            ti,
                            dj
                        ]
                    ),
            }

            row.update({
                key:
                    float(
                        value[
                            ti,
                            dj
                        ]
                    )
                for key,value
                in diag.items()
            })

            events.append(
                row
            )

            accepted.append(
                row
            )

        return (
            matched_tracks,
            matched_dets,
            events,
            accepted
        )

    def _associate_lost(
        self,
        tracks,
        items,
        frame_idx
    ):
        if (
            not tracks
            or
            not items
        ):
            return (
                set(),
                set(),
                [],
                []
            )

        dets = [
            d
            for _,d
            in items
        ]

        C,diag = pairwise_lost_cost(
            tracks,
            dets,
            self.cfg,
            self.device,
            self.kf
        )

        matched_tracks = set()
        matched_dets = set()

        events = []
        accepted = []

        for ti,dj in hungarian(
            C
        ):
            t = tracks[
                ti
            ]

            global_idx,d = (
                items[
                    dj
                ]
            )

            self.update_track(
                t,
                d,
                frame_idx,
                "YOLO_REID"
            )

            matched_tracks.add(
                t.track_id
            )

            matched_dets.add(
                global_idx
            )

            row = {
                "event":
                    "REACTIVATION",

                "track_id":
                    t.track_id,

                "detection_index":
                    int(
                        global_idx
                    ),

                "cost":
                    float(
                        C[
                            ti,
                            dj
                        ]
                    ),
            }

            row.update({
                key:
                    float(
                        value[
                            ti,
                            dj
                        ]
                    )
                for key,value
                in diag.items()
            })

            events.append(
                row
            )

            accepted.append(
                row
            )

        return (
            matched_tracks,
            matched_dets,
            events,
            accepted
        )

    # --------------------------------------------------------
    # Delayed births
    # --------------------------------------------------------
    def _candidates(
        self,
        items,
        frame_idx
    ):
        events = []
        newborn = set()

        for c in self.candidates:
            c.gap += 1
            c.age += 1

        dets = [
            d
            for _,d
            in items
        ]

        matched_candidates = set()
        matched_detections = set()

        if (
            self.candidates
            and
            dets
        ):
            C = np.full(
                (
                    len(
                        self.candidates
                    ),
                    len(
                        dets
                    )
                ),
                np.inf
            )

            for i,c in enumerate(
                self.candidates
            ):
                px = (
                    c.cx
                    +
                    c.vx
                    * max(
                        1,
                        c.gap
                    )
                )

                py = (
                    c.cy
                    +
                    c.vy
                    * max(
                        1,
                        c.gap
                    )
                )

                for j,d in enumerate(
                    dets
                ):
                    dist = math.hypot(
                        d.cx-px,
                        d.cy-py
                    )

                    if (
                        dist
                        >
                        self.cfg[
                            "birth_motion_px"
                        ]
                    ):
                        continue

                    iou = mask_iou(
                        c.full_mask,
                        d.full_mask
                    )

                    app = (
                        1.0
                        -
                        float(
                            np.clip(
                                np.dot(
                                    c.appearance,
                                    d.appearance
                                ),
                                -1.0,
                                1.0
                            )
                        )
                    )

                    cost = (
                        0.55
                        * min(
                            dist
                            /
                            self.cfg[
                                "birth_motion_px"
                            ],
                            1.0
                        )
                        +
                        0.20
                        * (
                            1.0-iou
                        )
                        +
                        0.25
                        * app
                    )

                    if (
                        cost
                        <=
                        self.cfg[
                            "birth_max_cost"
                        ]
                    ):
                        C[
                            i,j
                        ] = cost

            for ci,dj in hungarian(
                C
            ):
                c = self.candidates[
                    ci
                ]

                d = dets[
                    dj
                ]

                dt = max(
                    1,
                    c.gap
                )

                obs_vx = (
                    d.cx-c.cx
                )/dt

                obs_vy = (
                    d.cy-c.cy
                )/dt

                c.vx = (
                    0.6*c.vx
                    +
                    0.4*obs_vx
                )

                c.vy = (
                    0.6*c.vy
                    +
                    0.4*obs_vy
                )

                c.cx = d.cx
                c.cy = d.cy

                c.bbox = d.bbox
                c.full_mask = d.full_mask.copy()
                c.small_mask = d.small_mask.copy()

                c.area = d.area

                c.orientation = smooth_axial(
                    c.orientation,
                    d.orientation,
                    0.75
                )

                c.appearance = (
                    0.8*c.appearance
                    +
                    0.2*d.appearance
                )

                norm = float(
                    np.linalg.norm(
                        c.appearance
                    )
                )

                if norm > 1e-12:
                    c.appearance /= norm

                c.confidence = d.confidence
                c.hits += 1

                if c.gap == 1:
                    c.consecutive_hits += 1
                else:
                    c.consecutive_hits = 1

                c.gap = 0

                matched_candidates.add(
                    ci
                )

                matched_detections.add(
                    dj
                )

        for i,c in enumerate(
            self.candidates
        ):
            if i not in matched_candidates:
                c.consecutive_hits = 0

        for j,(global_idx,d) in enumerate(
            items
        ):
            if j in matched_detections:
                continue

            self.candidates.append(
                Candidate(
                    self.next_candidate_id,
                    d.cx,
                    d.cy,
                    0.0,
                    0.0,
                    d.bbox,
                    d.full_mask.copy(),
                    d.small_mask.copy(),
                    d.area,
                    d.orientation,
                    d.confidence,
                    d.appearance.copy()
                )
            )

            events.append({
                "event":
                    "CANDIDATE_NEW",

                "candidate_id":
                    self.next_candidate_id,

                "detection_index":
                    int(global_idx)
            })

            self.next_candidate_id += 1

        self.candidates = [
            c
            for c in self.candidates
            if (
                c.gap
                <=
                self.cfg[
                    "birth_max_gap"
                ]
            )
        ]

        promoted = set()

        for c in self.candidates:
            if (
                c.consecutive_hits
                >=
                self.cfg[
                    "birth_min_hits"
                ]
            ):
                t = self.create_track(
                    c,
                    frame_idx
                )

                newborn.add(
                    t.track_id
                )

                promoted.add(
                    c.candidate_id
                )

                events.append({
                    "event":
                        "BIRTH_CONFIRMED",

                    "candidate_id":
                        c.candidate_id,

                    "track_id":
                        t.track_id
                })

        self.candidates = [
            c
            for c in self.candidates
            if (
                c.candidate_id
                not in promoted
            )
        ]

        return (
            events,
            newborn
        )

    # ========================================================
    # MAIN UPDATE
    # ========================================================
    def update(
        self,
        frame_idx,
        frame,
        detections
    ):
        events = []
        accepted = []
        memlogs = []

        pre_active = {
            t.track_id
            for t in self.tracks
            if t.lost == 0
        }

        pre_lost = {
            t.track_id
            for t in self.tracks
            if t.lost > 0
        }

        # Snapshot of identity masks represented at t-1.
        seed_snapshot = {
            t.track_id: {
                "full_mask":
                    t.full_mask.copy(),

                "area":
                    float(t.area),
            }
            for t in self.tracks
            if t.track_id
            in pre_active
        }

        self.predict_all()

        active_memory_before = (
            self.memory.active_ids(
                frame_idx
            )
        )

        free_for_risk = [
            t
            for t in self.tracks
            if (
                t.track_id
                in pre_active
                and
                t.track_id
                not in active_memory_before
            )
        ]

        risk_groups = (
            self.memory.risk_groups(
                free_for_risk,
                detections,
                active_memory_before,
                frame_idx
            )
            if frame_idx > 0
            else []
        )

        risk_ids = set()

        for group in risk_groups:
            risk_ids.update(
                group[
                    "track_ids"
                ]
            )

        available = set(
            range(
                len(detections)
            )
        )

        matched_tracks = set()
        matched_detections = set()

        # ====================================================
        # LEVEL 2 ALREADY ACTIVE — SAM2
        # ====================================================
        for ep in list(
            self.memory.episodes
        ):
            if not (
                ep.active
                and
                ep.seed_frame < frame_idx <= ep.end_frame
            ):
                continue

            handled,consumed,logs = (
                self.memory.apply(
                    ep,
                    frame_idx,
                    frame,
                    detections,
                    available,
                    self,
                    target_track_ids=None,
                    evaluate_release=True
                )
            )

            matched_tracks |= handled
            matched_detections |= consumed
            available -= consumed

            memlogs.extend(
                logs
            )

            for tid in handled:
                self.failure_streak[
                    tid
                ] = 0

        # ====================================================
        # LEVEL 0 — Stage 1
        # ====================================================
        high = [
            (i,d)
            for i,d in enumerate(
                detections
            )
            if (
                i in available
                and
                d.confidence
                >=
                self.cfg[
                    "high_conf"
                ]
            )
        ]

        low = [
            (i,d)
            for i,d in enumerate(
                detections
            )
            if (
                i in available
                and
                self.cfg[
                    "low_conf"
                ]
                <= d.confidence
                <
                self.cfg[
                    "high_conf"
                ]
            )
        ]

        active = [
            t
            for t in self.tracks
            if (
                t.track_id
                in pre_active
                and
                t.track_id
                not in matched_tracks
                and
                t.track_id
                not in
                self.memory.active_ids(
                    frame_idx
                )
            )
        ]

        mt,md,ev,acc = (
            self._associate_active(
                active,
                high,
                "primary",
                frame_idx,
                "MATCH_PRIMARY"
            )
        )

        matched_tracks |= mt
        matched_detections |= md
        events.extend(ev)
        accepted.extend(acc)

        # ====================================================
        # LEVEL 0 — Stage 2
        # ====================================================
        active_stage2 = [
            t
            for t in active
            if (
                t.track_id
                not in matched_tracks
            )
        ]

        remaining_stage2 = [
            item
            for item in (
                high
                +
                low
            )
            if (
                item[0]
                not in matched_detections
            )
        ]

        mt2,md2,ev2,acc2 = (
            self._associate_active(
                active_stage2,
                remaining_stage2,
                "secondary",
                frame_idx,
                "MATCH_SECONDARY"
            )
        )

        matched_tracks |= mt2
        matched_detections |= md2
        events.extend(ev2)
        accepted.extend(acc2)

        normal_matched = (
            mt
            |
            mt2
        )

        # Tracks that recovered from a previous bridge.
        for tid in normal_matched:
            old_streak = int(
                self.failure_streak.get(
                    tid,
                    0
                )
            )

            if old_streak > 0:
                events.append({
                    "event":
                        "PREDICTIVE_BRIDGE_RECOVERED",

                    "track_id":
                        int(tid),

                    "previous_failure_streak":
                        old_streak,
                })

            self.failure_streak[
                tid
            ] = 0

        # ====================================================
        # Failure detection BEFORE bridge
        # ====================================================
        failed_active_ids = {
            t.track_id
            for t in active
            if (
                t.track_id
                not in matched_tracks
            )
        }

        for tid in failed_active_ids:
            self.failure_streak[
                tid
            ] = (
                int(
                    self.failure_streak.get(
                        tid,
                        0
                    )
                )
                + 1
            )

            events.append({
                "event":
                    "ACTIVE_ASSOCIATION_FAILURE",

                "track_id":
                    int(tid),

                "failure_streak":
                    int(
                        self.failure_streak[
                            tid
                        ]
                    ),
            })

        # If an active track fails outside an interaction-risk
        # region, it follows the ordinary LOST lifecycle. The
        # bridge is specific to plausible interactions.
        bridge_candidates = {
            tid
            for tid in failed_active_ids
            if tid in risk_ids
        }

        # ====================================================
        # Check whether LEVEL 1 must escalate to LEVEL 2
        # ====================================================
        triggers = (
            self.memory.escalation_triggers(
                risk_groups,
                failed_active_ids,
                self.failure_streak,
                frame_idx
            )
        )

        escalation_failed_ids = set()

        for trig in triggers:
            escalation_failed_ids.update(
                trig[
                    "failed_track_ids"
                ]
            )

        # ====================================================
        # LEVEL 1 — Predictive Bridge
        #
        # Bridge only failures that:
        #   - are inside an interaction-risk region,
        #   - are NOT selected for immediate SAM2 escalation,
        #   - have not yet reached escalation persistence.
        # ====================================================
        by_id_now = self.by_id()

        for tid in sorted(
            bridge_candidates
            -
            escalation_failed_ids
        ):
            t = by_id_now.get(
                tid
            )

            if t is None:
                continue

            streak = int(
                self.failure_streak.get(
                    tid,
                    0
                )
            )

            if (
                streak
                >=
                self.cfg[
                    "bridge_escalation_streak"
                ]
            ):
                # Should normally be captured by an escalation
                # trigger; if not, do not prolong synthetic
                # tracking indefinitely.
                continue

            bridged = self.predictive_bridge(
                t,
                frame_idx
            )

            if bridged:
                matched_tracks.add(
                    tid
                )

                events.append({
                    "event":
                        "PREDICTIVE_BRIDGE_UPDATE",

                    "track_id":
                        int(tid),

                    "failure_streak":
                        streak,

                    "pred_cx":
                        float(t.cx),

                    "pred_cy":
                        float(t.cy),

                    "pred_vx":
                        float(t.vx),

                    "pred_vy":
                        float(t.vy),
                })

        # ====================================================
        # LEVEL 2 — SAM2 escalation
        # ====================================================
        for trigger in triggers:
            ids = set(
                trigger[
                    "track_ids"
                ]
            )

            if (
                ids
                &
                self.memory.active_ids(
                    frame_idx
                )
            ):
                continue

            if not all(
                tid in seed_snapshot
                for tid in ids
            ):
                continue

            events.append({
                "event":
                    "PREDICTIVE_BRIDGE_ESCALATE",

                "track_ids":
                    ",".join(
                        map(
                            str,
                            sorted(ids)
                        )
                    ),

                "failed_track_ids":
                    ",".join(
                        map(
                            str,
                            trigger[
                                "failed_track_ids"
                            ]
                        )
                    ),

                "reason":
                    trigger[
                        "reason"
                    ],
            })

            ep = self.memory.start(
                trigger,
                seed_snapshot,
                frame_idx-1
            )

            if ep is None:
                continue

            target_failed = set(
                trigger[
                    "failed_track_ids"
                ]
            )

            # A track may have already been bridged in an earlier
            # group only if groups overlap unexpectedly; remove it
            # from matched before SAM2 takes over.
            for tid in target_failed:
                matched_tracks.discard(
                    tid
                )

            remaining_for_memory = (
                available
                -
                matched_detections
            )

            handled,consumed,logs = (
                self.memory.apply(
                    ep,
                    frame_idx,
                    frame,
                    detections,
                    remaining_for_memory,
                    self,
                    target_track_ids=
                        target_failed,
                    evaluate_release=
                        False
                )
            )

            matched_tracks |= handled
            matched_detections |= consumed
            available -= consumed
            memlogs.extend(logs)

            for tid in ids:
                self.failure_streak[
                    tid
                ] = 0

        # ====================================================
        # Pre-existing LOST re-ID
        # ====================================================
        lost_tracks = [
            t
            for t in self.tracks
            if (
                t.track_id
                in pre_lost
                and
                t.track_id
                not in matched_tracks
                and
                t.track_id
                not in
                self.memory.active_ids(
                    frame_idx
                )
            )
        ]

        remaining_lost = [
            item
            for item in (
                high
                +
                low
            )
            if (
                item[0]
                not in matched_detections
                and
                item[0]
                in available
            )
        ]

        mt,md,ev,acc = (
            self._associate_lost(
                lost_tracks,
                remaining_lost,
                frame_idx
            )
        )

        matched_tracks |= mt
        matched_detections |= md
        events.extend(ev)
        accepted.extend(acc)

        for tid in mt:
            self.failure_streak[
                tid
            ] = 0

        # ====================================================
        # Delayed births
        # ====================================================
        unmatched_high = [
            item
            for item in high
            if (
                item[0]
                not in matched_detections
                and
                item[0]
                in available
            )
        ]

        candidate_events,newborn_ids = (
            self._candidates(
                unmatched_high,
                frame_idx
            )
        )

        events.extend(
            candidate_events
        )

        matched_tracks |= (
            newborn_ids
        )

        # ====================================================
        # LOST lifecycle
        # ====================================================
        expired = []

        for t in self.tracks:
            if (
                t.track_id
                not in matched_tracks
            ):
                t.lost += 1
                t.state = "lost"

                events.append({
                    "event":
                        "TRACK_LOST",

                    "track_id":
                        t.track_id,

                    "lost_frames":
                        t.lost
                })

                if (
                    t.lost
                    >
                    self.cfg[
                        "max_lost"
                    ]
                ):
                    expired.append(
                        t.track_id
                    )

        if expired:
            expired_set = set(
                expired
            )

            self.tracks = [
                t
                for t in self.tracks
                if (
                    t.track_id
                    not in expired_set
                )
            ]

            for tid in expired:
                events.append({
                    "event":
                        "TRACK_EXPIRED",

                    "track_id":
                        tid
                })

                self.failure_streak.pop(
                    tid,
                    None
                )

                self.bridge_total.pop(
                    tid,
                    None
                )

        visible = [
            t
            for t in self.tracks
            if (
                t.lost == 0
                and
                t.state
                == "confirmed"
            )
        ]

        return (
            visible,
            events,
            accepted,
            memlogs
        )


def default_cfg():
    return {
        # ====================================================
        # YOLO
        # ====================================================
        "infer_conf": 0.10,
        "high_conf": 0.35,
        "low_conf": 0.10,

        "imgsz": 640,
        "nms_iou": 0.70,
        "max_det": 100,

        # ====================================================
        # MAFT
        # ====================================================
        "max_lost": 90,

        "primary_motion_px": 70.0,
        "primary_max_cost": 0.50,

        "primary_weights": {
            "position": 0.35,
            "mask": 0.30,
            "velocity": 0.08,
            "orientation": 0.12,
            "appearance": 0.15,
        },

        "secondary_motion_px": 105.0,
        "secondary_max_cost": 0.58,

        "secondary_weights": {
            "position": 0.35,
            "mask": 0.25,
            "velocity": 0.07,
            "orientation": 0.13,
            "appearance": 0.20,
        },

        "velocity_smoothing": 0.70,
        "appearance_smoothing": 0.90,
        "orientation_smoothing": 0.80,

        # ====================================================
        # Kalman LOST re-ID
        # ====================================================
        "kalman_measurement_sigma_px": 5.0,
        "kalman_process_accel_sigma_px": 6.0,

        "kalman_init_pos_sigma_px": 10.0,
        "kalman_init_vel_sigma_px": 20.0,

        "lost_gate_d2": 18.42,
        "lost_abs_motion_cap_px": 220.0,
        "lost_max_cost": 0.54,

        "lost_weights": {
            "position": 0.30,
            "mask": 0.12,
            "velocity": 0.08,
            "orientation": 0.20,
            "appearance": 0.30,
        },

        # ====================================================
        # Delayed birth
        # ====================================================
        "birth_min_hits": 5,
        "birth_max_gap": 2,

        "birth_motion_px": 60.0,
        "birth_max_cost": 0.52,

        "small_mask_scale": 0.125,

        # ====================================================
        # Interaction risk state
        # ====================================================
        "risk_bbox_iou": 0.15,
        "risk_center_scale": 0.40,

        "risk_roi_expand": 0.22,
        "risk_max_cluster_size": 5,

        # ====================================================
        # LEVEL 1 — PREDICTIVE BRIDGE
        # ====================================================

        # First failed frame -> bridge.
        # Second consecutive failed frame -> SAM2 escalation.
        "bridge_escalation_streak": 2,

        # Immediate SAM2 only when a merge/count-drop occurs
        # and at least two identities fail simultaneously.
        "bridge_immediate_failed_tracks": 2,

        "bridge_confidence_decay": 0.85,

        # ====================================================
        # LEVEL 2 — SAM2
        # ====================================================
        "memory_max_active_episodes": 2,
        "memory_max_new_per_frame": 1,

        "memory_cooldown_frames": 12,

        # If horizon ends and ambiguity persists, allow a quick
        # reevaluation instead of a long forced cooldown.
        "memory_horizon_retry_delay_frames": 1,
        "memory_abort_retry_delay_frames": 1,

        "sam2_model_id":
            "facebook/sam2.1-hiera-base-plus",

        # 18 frames = 0.75 s @ 24 FPS.
        "memory_horizon_frames": 18,

        "memory_min_area_ratio": 0.25,
        "memory_max_area_ratio": 4.00,

        "memory_match_iou": 0.10,
        "memory_match_center_px": 70.0,
        "memory_match_max_cost": 0.85,

        "release_iou": 0.22,
        "release_bbox_iou": 0.12,
        "release_patience": 3,

        "memory_suppress_iou": 0.04,
    }


@dataclass
class BurnInTracklet:
    provisional_id: int
    first_frame: int
    last_frame: int

    cx: float
    cy: float
    vx: float
    vy: float

    bbox: tuple
    full_mask: np.ndarray
    small_mask: np.ndarray

    area: float
    orientation: float
    appearance: np.ndarray
    confidence: float

    hits: int = 1
    age: int = 1
    consecutive_hits: int = 1
    gap: int = 0
    confidence_sum: float = 0.0

    # The most recent real detector observation.
    last_detection: object = None

    @property
    def mean_confidence(self):
        return (
            float(self.confidence_sum) / max(1, int(self.hits))
        )

    def coverage(self, lock_frame):
        span = max(
            1,
            int(lock_frame) - int(self.first_frame) + 1
        )
        return float(self.hits) / float(span)

    def last_gap(self, lock_frame):
        return max(
            0,
            int(lock_frame) - int(self.last_frame)
        )

    def predicted_centroid(self, lock_frame):
        gap = self.last_gap(lock_frame)
        return (
            float(self.cx + self.vx * gap),
            float(self.cy + self.vy * gap),
        )


def pairwise_burnin_cost(
    tracklets,
    detections,
    frame_idx,
    cfg,
    device
):
    """
    Lightweight mask-aware temporal association used ONLY during
    the initialization burn-in.

    It reuses the frozen secondary MAFT weights and max cost.
    """
    if not tracklets or not detections:
        return (
            np.empty((len(tracklets), len(detections))),
            {}
        )

    T = len(tracklets)
    D = len(detections)

    gaps = np.asarray([
        max(1, int(frame_idx) - int(t.last_frame))
        for t in tracklets
    ], dtype=np.float32)

    pred = np.asarray([
        [
            float(t.cx + t.vx * g),
            float(t.cy + t.vy * g)
        ]
        for t,g in zip(tracklets, gaps)
    ], dtype=np.float32)

    obs = np.asarray([
        [float(d.cx), float(d.cy)]
        for d in detections
    ], dtype=np.float32)

    pg = torch.tensor(pred, device=device)
    og = torch.tensor(obs, device=device)

    diff = og[None] - pg[:,None]
    residual = torch.linalg.norm(diff, dim=2)

    # Motion allowance scales with temporal gap.
    lim = torch.tensor(
        cfg["secondary_motion_px"] * gaps,
        dtype=torch.float32,
        device=device
    )[:,None]

    dpos = (residual / lim.clamp_min(1.0)).clamp(0,1)

    shifted_masks = np.stack([
        shift_small(
            t.small_mask,
            t.vx * g,
            t.vy * g,
            cfg["small_mask_scale"]
        )
        for t,g in zip(tracklets, gaps)
    ]).astype(np.float32)

    det_masks = np.stack([
        d.small_mask
        for d in detections
    ]).astype(np.float32)

    A = torch.tensor(
        shifted_masks,
        device=device
    ).flatten(1)

    B = torch.tensor(
        det_masks,
        device=device
    ).flatten(1)

    inter = A @ B.T
    union = (
        A.sum(1, keepdim=True)
        +
        B.sum(1, keepdim=True).T
        -
        inter
    ).clamp_min(1e-6)

    piou = inter / union
    dmask = 1.0 - piou

    # Observed velocity over actual gap vs stored velocity.
    last = torch.tensor(
        [[t.cx,t.cy] for t in tracklets],
        device=device
    )

    dt = torch.tensor(
        gaps,
        device=device
    )[:,None,None]

    obs_v = (
        og[None] - last[:,None]
    ) / dt.clamp_min(1.0)

    pred_v = torch.tensor(
        [[t.vx,t.vy] for t in tracklets],
        device=device
    )[:,None].expand(-1,D,-1)

    obs_speed = torch.linalg.norm(
        obs_v,
        dim=2
    )

    pred_speed = torch.linalg.norm(
        pred_v,
        dim=2
    )

    cos = (
        (obs_v * pred_v).sum(2)
        /
        (obs_speed * pred_speed).clamp_min(1e-6)
    ).clamp(-1,1)

    ddir = (1.0 - cos) / 2.0

    ddir = torch.where(
        pred_speed < 0.5,
        torch.zeros_like(ddir),
        ddir
    )

    dsp = (
        torch.abs(obs_speed - pred_speed)
        /
        pred_speed.clamp_min(2.0)
    ).clamp(0,1)

    dvel = 0.6*ddir + 0.4*dsp

    ta = torch.tensor(
        [t.orientation for t in tracklets],
        device=device
    )[:,None]

    da = torch.tensor(
        [d.orientation for d in detections],
        device=device
    )[None]

    dtheta = torch.nan_to_num(
        (1.0 - torch.cos(2.0*(ta-da))) / 2.0,
        nan=0.5
    ).clamp(0,1)

    AA = torch.tensor(
        np.asarray([t.appearance for t in tracklets]),
        device=device
    )

    BB = torch.tensor(
        np.asarray([d.appearance for d in detections]),
        device=device
    )

    AA = (
        AA
        /
        torch.linalg.norm(
            AA,
            dim=1,
            keepdim=True
        ).clamp_min(1e-8)
    )

    BB = (
        BB
        /
        torch.linalg.norm(
            BB,
            dim=1,
            keepdim=True
        ).clamp_min(1e-8)
    )

    dapp = (
        1.0
        -
        (AA @ BB.T).clamp(-1,1)
    ).clamp(0,2)

    w = cfg["secondary_weights"]

    C = (
        w["position"] * dpos
        +
        w["mask"] * dmask
        +
        w["velocity"] * dvel
        +
        w["orientation"] * dtheta
        +
        w["appearance"] * dapp
    )

    feasible = (
        (residual <= lim)
        &
        (C <= cfg["secondary_max_cost"])
    )

    C = torch.where(
        feasible,
        C,
        torch.full_like(
            C,
            float("inf")
        )
    )

    return (
        C.detach().cpu().numpy(),
        {
            "motion_residual_px":
                residual.detach().cpu().numpy(),

            "d_pos":
                dpos.detach().cpu().numpy(),

            "d_mask":
                dmask.detach().cpu().numpy(),

            "d_vel":
                dvel.detach().cpu().numpy(),

            "d_theta":
                dtheta.detach().cpu().numpy(),

            "d_app":
                dapp.detach().cpu().numpy(),

            "pred_iou":
                piou.detach().cpu().numpy(),
        }
    )


def update_burnin_tracklet(
    t,
    d,
    frame_idx,
    cfg
):
    dt = max(
        1,
        int(frame_idx) - int(t.last_frame)
    )

    obs_vx = (
        float(d.cx) - float(t.cx)
    ) / dt

    obs_vy = (
        float(d.cy) - float(t.cy)
    ) / dt

    alpha = cfg["velocity_smoothing"]

    t.vx = (
        alpha * float(t.vx)
        +
        (1-alpha) * obs_vx
    )

    t.vy = (
        alpha * float(t.vy)
        +
        (1-alpha) * obs_vy
    )

    t.cx = float(d.cx)
    t.cy = float(d.cy)

    t.bbox = d.bbox
    t.full_mask = d.full_mask.copy()
    t.small_mask = d.small_mask.copy()
    t.area = float(d.area)

    t.orientation = smooth_axial(
        t.orientation,
        d.orientation,
        cfg["orientation_smoothing"]
    )

    beta = cfg["appearance_smoothing"]

    t.appearance = (
        beta * t.appearance
        +
        (1-beta) * d.appearance
    )

    n = float(
        np.linalg.norm(
            t.appearance
        )
    )

    if n > 1e-12:
        t.appearance /= n

    t.confidence = float(
        d.confidence
    )

    t.confidence_sum += float(
        d.confidence
    )

    t.last_frame = int(
        frame_idx
    )

    t.hits += 1
    t.age = (
        int(frame_idx)
        -
        int(t.first_frame)
        +
        1
    )

    t.consecutive_hits += 1
    t.gap = 0
    t.last_detection = d


def pairwise_complement_cost(
    tracks,
    detections,
    cfg,
    device
):
    """
    Closed-set recovery cost.

    Same component weights and same absolute motion/cost limits
    as frozen LOST re-ID, but without the Mahalanobis hard gate.
    The candidate identity set is already restricted to latent IDs.
    """
    if not tracks or not detections:
        return (
            np.empty((len(tracks), len(detections))),
            {}
        )

    pred = np.asarray([
        [float(t.kx[0]), float(t.kx[1])]
        for t in tracks
    ], dtype=np.float32)

    obs = np.asarray([
        [float(d.cx), float(d.cy)]
        for d in detections
    ], dtype=np.float32)

    pg = torch.tensor(
        pred,
        device=device
    )

    og = torch.tensor(
        obs,
        device=device
    )

    diff = og[None] - pg[:,None]

    eu = torch.linalg.norm(
        diff,
        dim=2
    )

    dpos = (
        eu
        /
        float(
            cfg[
                "lost_abs_motion_cap_px"
            ]
        )
    ).clamp(0,1)

    shifted_masks = np.stack([
        shift_small(
            t.small_mask,
            float(t.kx[0]-t.cx),
            float(t.kx[1]-t.cy),
            cfg["small_mask_scale"]
        )
        for t in tracks
    ]).astype(np.float32)

    det_masks = np.stack([
        d.small_mask
        for d in detections
    ]).astype(np.float32)

    A = torch.tensor(
        shifted_masks,
        device=device
    ).flatten(1)

    B = torch.tensor(
        det_masks,
        device=device
    ).flatten(1)

    inter = A @ B.T

    union = (
        A.sum(1, keepdim=True)
        +
        B.sum(1, keepdim=True).T
        -
        inter
    ).clamp_min(1e-6)

    piou = inter / union
    dmask = 1.0 - piou

    last = torch.tensor(
        [[t.cx,t.cy] for t in tracks],
        device=device
    )

    dt = torch.tensor(
        [max(1, int(t.lost)+1) for t in tracks],
        device=device
    )[:,None,None]

    obs_v = (
        og[None] - last[:,None]
    ) / dt

    pred_v = torch.tensor(
        [[t.kx[2],t.kx[3]] for t in tracks],
        device=device
    )[:,None].expand(
        -1,
        len(detections),
        -1
    )

    obs_speed = torch.linalg.norm(
        obs_v,
        dim=2
    )

    pred_speed = torch.linalg.norm(
        pred_v,
        dim=2
    )

    cos = (
        (obs_v*pred_v).sum(2)
        /
        (obs_speed*pred_speed).clamp_min(1e-6)
    ).clamp(-1,1)

    ddir = (
        1.0 - cos
    ) / 2.0

    ddir = torch.where(
        pred_speed < 0.5,
        torch.zeros_like(ddir),
        ddir
    )

    dsp = (
        torch.abs(
            obs_speed-pred_speed
        )
        /
        pred_speed.clamp_min(2.0)
    ).clamp(0,1)

    dvel = 0.6*ddir + 0.4*dsp

    ta = torch.tensor(
        [t.orientation for t in tracks],
        device=device
    )[:,None]

    da = torch.tensor(
        [d.orientation for d in detections],
        device=device
    )[None]

    dtheta = torch.nan_to_num(
        (1.0-torch.cos(2*(ta-da)))/2.0,
        nan=0.5
    ).clamp(0,1)

    AA = torch.tensor(
        np.asarray(
            [t.appearance for t in tracks]
        ),
        device=device
    )

    BB = torch.tensor(
        np.asarray(
            [d.appearance for d in detections]
        ),
        device=device
    )

    AA = (
        AA
        /
        torch.linalg.norm(
            AA,
            dim=1,
            keepdim=True
        ).clamp_min(1e-8)
    )

    BB = (
        BB
        /
        torch.linalg.norm(
            BB,
            dim=1,
            keepdim=True
        ).clamp_min(1e-8)
    )

    dapp = (
        1.0
        -
        (AA @ BB.T).clamp(-1,1)
    ).clamp(0,2)

    w = cfg["lost_weights"]

    C = (
        w["position"] * dpos
        +
        w["mask"] * dmask
        +
        w["velocity"] * dvel
        +
        w["orientation"] * dtheta
        +
        w["appearance"] * dapp
    )

    # Structural change: no Mahalanobis hard gate.
    feasible = (
        (
            eu
            <=
            cfg[
                "lost_abs_motion_cap_px"
            ]
        )
        &
        (
            C
            <=
            cfg[
                "lost_max_cost"
            ]
        )
    )

    C = torch.where(
        feasible,
        C,
        torch.full_like(
            C,
            float("inf")
        )
    )

    return (
        C.detach().cpu().numpy(),
        {
            "motion_residual_px":
                eu.detach().cpu().numpy(),

            "d_pos":
                dpos.detach().cpu().numpy(),

            "d_mask":
                dmask.detach().cpu().numpy(),

            "d_vel":
                dvel.detach().cpu().numpy(),

            "d_theta":
                dtheta.detach().cpu().numpy(),

            "d_app":
                dapp.detach().cpu().numpy(),

            "pred_iou":
                piou.detach().cpu().numpy(),
        }
    )


class FixedPopulationMAFT(
    MAFTMemoryTracker
):
    """
    FP-MAFT.

    - N identities are initialized from persistent temporal tracklets.
    - No births after lock.
    - No ID recycling.
    - No ID expiration.
    - Complement Recovery operates only on latent IDs and free detections.
    """

    def __init__(
        self,
        cfg,
        device,
        memory,
        n_fish
    ):
        cfg = dict(cfg)

        cfg[
            "max_lost"
        ] = 10**9

        super().__init__(
            cfg=cfg,
            device=device,
            memory=memory
        )

        self.n_fish = int(
            n_fish
        )

        self.population_locked = False
        self.fixed_ids = set()

        self.ignored_extra_detections = 0
        self.complement_recoveries = 0

    def create_track(
        self,
        c,
        frame_idx
    ):
        if (
            self.population_locked
            or
            len(self.tracks)
            >=
            self.n_fish
        ):
            raise RuntimeError(
                "FP-MAFT forbids IDs beyond the fixed population."
            )

        return super().create_track(
            c,
            frame_idx
        )

    def _candidates(
        self,
        items,
        frame_idx
    ):
        # No births after the fixed-population lock.
        self.candidates = []

        return (
            [],
            set()
        )

    def initialize_from_tracklets(
        self,
        selected_tracklets,
        lock_frame
    ):
        if self.population_locked:
            raise RuntimeError(
                "Population already initialized."
            )

        if len(
            selected_tracklets
        ) != self.n_fish:
            raise RuntimeError(
                f"Expected exactly {self.n_fish} selected tracklets, "
                f"got {len(selected_tracklets)}."
            )

        # Stable deterministic ID ordering based on the predicted
        # position at the common lock frame.
        ordered = sorted(
            selected_tracklets,
            key=lambda t: (
                round(
                    t.predicted_centroid(
                        lock_frame
                    )[1],
                    3
                ),
                round(
                    t.predicted_centroid(
                        lock_frame
                    )[0],
                    3
                ),
            )
        )

        events = []

        for seed in ordered:

            d = seed.last_detection

            if d is None:
                raise RuntimeError(
                    "Selected burn-in tracklet has no real observation."
                )

            c = Candidate(
                candidate_id=
                    self.next_candidate_id,

                cx=
                    float(
                        d.cx
                    ),

                cy=
                    float(
                        d.cy
                    ),

                vx=
                    float(
                        seed.vx
                    ),

                vy=
                    float(
                        seed.vy
                    ),

                bbox=
                    d.bbox,

                full_mask=
                    d.full_mask.copy(),

                small_mask=
                    d.small_mask.copy(),

                area=
                    float(
                        d.area
                    ),

                orientation=
                    float(
                        d.orientation
                    ),

                confidence=
                    float(
                        d.confidence
                    ),

                appearance=
                    d.appearance.copy(),

                hits=
                    int(
                        seed.hits
                    ),

                consecutive_hits=
                    int(
                        seed.consecutive_hits
                    ),

                gap=
                    0,

                age=
                    int(
                        seed.age
                    ),
            )

            self.next_candidate_id += 1

            t = self.create_track(
                c,
                int(
                    seed.last_frame
                )
            )

            gap = max(
                0,
                int(lock_frame)
                -
                int(seed.last_frame)
            )

            # Advance only the dynamic state to the common lock frame.
            # The last real mask/appearance observation remains preserved.
            for _ in range(
                gap
            ):
                t.kx,t.kP = (
                    self.kf.predict(
                        t.kx,
                        t.kP
                    )
                )

            if gap > 0:
                t.lost = int(
                    gap
                )
                t.state = "lost"
                t.last_source = (
                    "BURNIN_LATENT"
                )
            else:
                t.lost = 0
                t.state = "confirmed"
                t.last_source = (
                    "BURNIN_LOCK"
                )

            self.fixed_ids.add(
                int(
                    t.track_id
                )
            )

            events.append({
                "event":
                    "FIXED_ID_INITIALIZED_TEMPORAL",

                "track_id":
                    int(
                        t.track_id
                    ),

                "provisional_id":
                    int(
                        seed.provisional_id
                    ),

                "seed_hits":
                    int(
                        seed.hits
                    ),

                "seed_coverage":
                    float(
                        seed.coverage(
                            lock_frame
                        )
                    ),

                "seed_last_gap":
                    int(
                        gap
                    ),

                "detection_index":
                    -1,
            })

        expected_ids = set(
            range(
                1,
                self.n_fish + 1
            )
        )

        if len(
            self.tracks
        ) != self.n_fish:
            raise RuntimeError(
                "Temporal fixed-population initialization failed."
            )

        if self.fixed_ids != expected_ids:
            raise RuntimeError(
                "Unexpected fixed ID set."
            )

        self.population_locked = True
        self.candidates = []

        return events

    @staticmethod
    def _used_detection_indices(
        accepted,
        memlogs
    ):
        used = set()

        for row in accepted:
            idx = row.get(
                "detection_index",
                None
            )

            if (
                idx is not None
                and
                int(idx) >= 0
            ):
                used.add(
                    int(idx)
                )

        for row in memlogs:
            idx = row.get(
                "matched_detection",
                -1
            )

            if (
                idx is not None
                and
                int(idx) >= 0
            ):
                used.add(
                    int(idx)
                )

        return used

    def _complement_recovery(
        self,
        frame_idx,
        detections,
        used_detection_indices
    ):
        active_memory = (
            self.memory.active_ids(
                frame_idx
            )
        )

        latent_tracks = [
            t
            for t in self.tracks
            if (
                t.lost > 0
                and
                t.track_id
                not in active_memory
            )
        ]

        free_items = [
            (i,d)
            for i,d in enumerate(
                detections
            )
            if i not in used_detection_indices
        ]

        if (
            not latent_tracks
            or
            not free_items
        ):
            return (
                [],
                set(),
                set()
            )

        free_dets = [
            d
            for _,d
            in free_items
        ]

        C,diag = (
            pairwise_complement_cost(
                latent_tracks,
                free_dets,
                self.cfg,
                self.device
            )
        )

        events = []
        matched_tracks = set()
        matched_dets = set()

        for ti,dj in hungarian(
            C
        ):
            t = latent_tracks[
                ti
            ]

            global_idx,d = (
                free_items[
                    dj
                ]
            )

            self.update_track(
                t,
                d,
                frame_idx,
                "COMPLEMENT_REID"
            )

            self.failure_streak[
                t.track_id
            ] = 0

            matched_tracks.add(
                int(
                    t.track_id
                )
            )

            matched_dets.add(
                int(
                    global_idx
                )
            )

            row = {
                "event":
                    "COMPLEMENT_RECOVERY",

                "track_id":
                    int(
                        t.track_id
                    ),

                "detection_index":
                    int(
                        global_idx
                    ),

                "latent_pool_size":
                    int(
                        len(
                            latent_tracks
                        )
                    ),

                "free_pool_size":
                    int(
                        len(
                            free_items
                        )
                    ),

                "cost":
                    float(
                        C[
                            ti,
                            dj
                        ]
                    ),
            }

            row.update({
                key:
                    float(
                        value[
                            ti,
                            dj
                        ]
                    )
                for key,value
                in diag.items()
            })

            events.append(
                row
            )

        self.complement_recoveries += len(
            events
        )

        return (
            events,
            matched_tracks,
            matched_dets
        )

    def update(
        self,
        frame_idx,
        frame,
        detections
    ):
        if not self.population_locked:
            raise RuntimeError(
                "Call initialize_from_tracklets() first."
            )

        visible,events,accepted,memlogs = (
            super().update(
                frame_idx,
                frame,
                detections
            )
        )

        used = self._used_detection_indices(
            accepted,
            memlogs
        )

        comp_events,comp_tracks,comp_dets = (
            self._complement_recovery(
                frame_idx,
                detections,
                used
            )
        )

        if comp_events:
            events.extend(
                comp_events
            )

            accepted.extend(
                comp_events
            )

            used |= comp_dets

        extras = [
            i
            for i in range(
                len(detections)
            )
            if i not in used
        ]

        for i in extras:
            events.append({
                "event":
                    "EXTRA_DETECTION_IGNORED",

                "track_id":
                    -1,

                "detection_index":
                    int(i),

                "confidence":
                    float(
                        detections[
                            i
                        ].confidence
                    ),
            })

        self.ignored_extra_detections += len(
            extras
        )

        # Closed-population invariants.
        if len(
            self.tracks
        ) != self.n_fish:
            raise RuntimeError(
                f"Population invariant violated: "
                f"{len(self.tracks)} != {self.n_fish}"
            )

        current_ids = {
            int(
                t.track_id
            )
            for t in self.tracks
        }

        if current_ids != self.fixed_ids:
            raise RuntimeError(
                "Fixed identity set changed."
            )

        visible = [
            t
            for t in self.tracks
            if (
                t.lost == 0
                and
                t.state == "confirmed"
            )
        ]

        if len(
            visible
        ) > self.n_fish:
            raise RuntimeError(
                "Visible tracks exceed fixed population."
            )

        return (
            visible,
            events,
            accepted,
            memlogs
        )


def raw_to_detections(
    frame,
    raw_items,
    cfg
):
    out = []

    for item in raw_items:

        pts = np.asarray(
            item["polygon"],
            dtype=np.float32
        )

        if len(pts) < 3:
            continue

        g = polygon_geometry(
            pts
        )

        if g is None:
            continue

        mask = np.zeros(
            frame.shape[:2],
            dtype=np.uint8
        )

        cv2.fillPoly(
            mask,
            [
                np.round(
                    pts
                ).astype(
                    np.int32
                )
            ],
            1
        )

        mask = mask.astype(
            bool
        )

        out.append(
            Detection(
                det_index=
                    int(
                        item["det_index"]
                    ),

                cx=
                    g["cx"],

                cy=
                    g["cy"],

                bbox=
                    tuple(
                        map(
                            float,
                            item["bbox"]
                        )
                    ),

                full_mask=
                    mask,

                small_mask=
                    resize_bool_mask(
                        mask,
                        cfg[
                            "small_mask_scale"
                        ]
                    ),

                area=
                    g["area"],

                orientation=
                    g["orientation"],

                confidence=
                    float(
                        item["confidence"]
                    ),

                appearance=
                    appearance_hist(
                        frame,
                        mask
                    ),

                source=
                    "YOLO"
            )
        )

    return out


def build_burnin_tracklets(
    clip,
    raw_cache,
    cfg,
    lock_frame
):
    """
    Build provisional mask-aware tracklets from frame 0 through
    the common lock frame.
    """
    max_gap_frames = max(
        1,
        int(
            round(
                BURN_IN_MAX_GAP_SECONDS
                *
                float(
                    clip[
                        "fps"
                    ]
                )
            )
        )
    )

    tracklets = []
    next_pid = 1
    assignment_rows = []

    for fi in range(
        int(lock_frame) + 1
    ):
        frame = cv2.imread(
            str(
                clip[
                    "frame_paths"
                ][
                    fi
                ]
            )
        )

        if frame is None:
            raise RuntimeError(
                f"Unreadable frame: {clip['frame_paths'][fi]}"
            )

        detections = raw_to_detections(
            frame,
            raw_cache[
                fi
            ],
            cfg
        )

        # Tracklets whose most recent real observation is still
        # temporally close enough to be associated.
        active = [
            t
            for t in tracklets
            if (
                fi
                -
                int(
                    t.last_frame
                )
                <=
                max_gap_frames
            )
        ]

        matched_t = set()
        matched_d = set()

        if active and detections:

            C,diag = (
                pairwise_burnin_cost(
                    active,
                    detections,
                    fi,
                    cfg,
                    DEVICE
                )
            )

            for ti,dj in hungarian(
                C
            ):
                t = active[
                    ti
                ]

                d = detections[
                    dj
                ]

                update_burnin_tracklet(
                    t,
                    d,
                    fi,
                    cfg
                )

                matched_t.add(
                    int(
                        t.provisional_id
                    )
                )

                matched_d.add(
                    int(
                        dj
                    )
                )

                assignment_rows.append({
                    "frame":
                        int(
                            fi
                        ),

                    "provisional_id":
                        int(
                            t.provisional_id
                        ),

                    "detection_index":
                        int(
                            dj
                        ),

                    "event":
                        "BURNIN_MATCH",

                    "cost":
                        float(
                            C[
                                ti,
                                dj
                            ]
                        ),

                    "d_mask":
                        float(
                            diag[
                                "d_mask"
                            ][
                                ti,
                                dj
                            ]
                        ),

                    "d_pos":
                        float(
                            diag[
                                "d_pos"
                            ][
                                ti,
                                dj
                            ]
                        ),
                })

        # Increment gaps only for active tracklets not matched.
        for t in active:
            if (
                int(
                    t.provisional_id
                )
                not in matched_t
            ):
                t.gap = (
                    fi
                    -
                    int(
                        t.last_frame
                    )
                )

                t.consecutive_hits = 0

        # Any unmatched detection starts a provisional tracklet.
        for dj,d in enumerate(
            detections
        ):
            if dj in matched_d:
                continue

            t = BurnInTracklet(
                provisional_id=
                    int(
                        next_pid
                    ),

                first_frame=
                    int(
                        fi
                    ),

                last_frame=
                    int(
                        fi
                    ),

                cx=
                    float(
                        d.cx
                    ),

                cy=
                    float(
                        d.cy
                    ),

                vx=
                    0.0,

                vy=
                    0.0,

                bbox=
                    d.bbox,

                full_mask=
                    d.full_mask.copy(),

                small_mask=
                    d.small_mask.copy(),

                area=
                    float(
                        d.area
                    ),

                orientation=
                    float(
                        d.orientation
                    ),

                appearance=
                    d.appearance.copy(),

                confidence=
                    float(
                        d.confidence
                    ),

                hits=
                    1,

                age=
                    1,

                consecutive_hits=
                    1,

                gap=
                    0,

                confidence_sum=
                    float(
                        d.confidence
                    ),

                last_detection=
                    d,
            )

            tracklets.append(
                t
            )

            assignment_rows.append({
                "frame":
                    int(
                        fi
                    ),

                "provisional_id":
                    int(
                        next_pid
                    ),

                "detection_index":
                    int(
                        dj
                    ),

                "event":
                    "BURNIN_START",

                "cost":
                    np.nan,

                "d_mask":
                    np.nan,

                "d_pos":
                    np.nan,
            })

            next_pid += 1

    return (
        tracklets,
        pd.DataFrame(
            assignment_rows
        ),
        max_gap_frames
    )


def rank_burnin_tracklets(
    tracklets,
    lock_frame
):
    """
    Transparent lexicographic ranking:
      1) more hits,
      2) more recent final observation,
      3) higher coverage,
      4) higher mean confidence.
    """
    return sorted(
        tracklets,
        key=lambda t: (
            -int(
                t.hits
            ),

            int(
                t.last_gap(
                    lock_frame
                )
            ),

            -float(
                t.coverage(
                    lock_frame
                )
            ),

            -float(
                t.mean_confidence
            ),

            int(
                t.provisional_id
            ),
        )
    )


def select_fixed_seed_tracklets(
    tracklets,
    lock_frame,
    n_fish,
    max_gap_frames
):
    recent = [
        t
        for t in tracklets
        if (
            t.last_gap(
                lock_frame
            )
            <=
            max_gap_frames
        )
    ]

    ranked_recent = (
        rank_burnin_tracklets(
            recent,
            lock_frame
        )
    )

    selected = (
        ranked_recent[
            :n_fish
        ]
    )

    # If fewer than N recent tracklets exist, extend with the most
    # persistent older ones. This is explicit and logged.
    if len(
        selected
    ) < n_fish:

        already = {
            int(
                t.provisional_id
            )
            for t in selected
        }

        older = [
            t
            for t in rank_burnin_tracklets(
                tracklets,
                lock_frame
            )
            if (
                int(
                    t.provisional_id
                )
                not in already
            )
        ]

        selected.extend(
            older[
                :(
                    n_fish
                    -
                    len(
                        selected
                    )
                )
            ]
        )

    if len(
        selected
    ) != n_fish:
        raise RuntimeError(
            f"Temporal initialization found only {len(selected)} "
            f"seed tracklets for N={n_fish}."
        )

    return selected


def burnin_tables(
    tracklets,
    selected,
    lock_frame,
    burnin_frames
):
    selected_ids = {
        int(
            t.provisional_id
        )
        for t in selected
    }

    rows = []

    for t in rank_burnin_tracklets(
        tracklets,
        lock_frame
    ):
        pcx,pcy = (
            t.predicted_centroid(
                lock_frame
            )
        )

        rows.append({
            "provisional_id":
                int(
                    t.provisional_id
                ),

            "selected":
                int(
                    t.provisional_id
                    in selected_ids
                ),

            "first_frame":
                int(
                    t.first_frame
                ),

            "last_frame":
                int(
                    t.last_frame
                ),

            "hits":
                int(
                    t.hits
                ),

            "burnin_frames":
                int(
                    burnin_frames
                ),

            "coverage":
                float(
                    t.coverage(
                        lock_frame
                    )
                ),

            "last_gap":
                int(
                    t.last_gap(
                        lock_frame
                    )
                ),

            "mean_confidence":
                float(
                    t.mean_confidence
                ),

            "pred_lock_cx":
                float(
                    pcx
                ),

            "pred_lock_cy":
                float(
                    pcy
                ),
        })

    all_df = pd.DataFrame(
        rows
    )

    selected_df = (
        all_df[
            all_df[
                "selected"
            ] == 1
        ]
        .copy()
        .sort_values(
            [
                "hits",
                "last_gap",
                "coverage",
                "mean_confidence"
            ],
            ascending=[
                False,
                True,
                False,
                False
            ]
        )
    )

    return (
        all_df,
        selected_df
    )


def id_color_bgr(
    track_id
):
    # Deterministic color from identity number.
    hue = (
        int(
            track_id
        )
        *
        37
    ) % 180

    hsv = np.uint8(
        [[[
            hue,
            220,
            255
        ]]]
    )

    bgr = cv2.cvtColor(
        hsv,
        cv2.COLOR_HSV2BGR
    )[0,0]

    return tuple(
        int(x)
        for x in bgr
    )


def draw_track_mask(
    canvas,
    track,
    prefix
):
    color = id_color_bgr(
        track.track_id
    )

    mask_u8 = (
        track.full_mask
        .astype(
            np.uint8
        )
        *
        255
    )

    contours,_ = (
        cv2.findContours(
            mask_u8,
            cv2.RETR_EXTERNAL,
            cv2.CHAIN_APPROX_SIMPLE
        )
    )

    if contours:
        cv2.drawContours(
            canvas,
            contours,
            -1,
            color,
            2,
            lineType=
                cv2.LINE_AA
        )

    cx = int(
        round(
            track.cx
        )
    )

    cy = int(
        round(
            track.cy
        )
    )

    cv2.circle(
        canvas,
        (
            cx,
            cy
        ),
        3,
        color,
        -1
    )

    cv2.putText(
        canvas,
        f"{prefix}{track.track_id}",
        (
            cx + 4,
            max(
                15,
                cy - 4
            )
        ),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.45,
        color,
        1,
        cv2.LINE_AA
    )


def detector_slug(label):
    return (
        label
        .lower()
        .replace("-", "_")
    )


def event_count(
    events_df,
    name
):
    if (
        events_df.empty
        or
        "event"
        not in events_df.columns
    ):
        return 0

    return int(
        (
            events_df[
                "event"
            ]
            ==
            name
        ).sum()
    )


def run_fp_maft(
    clip,
    detector_label,
    raw_cache
):
    slug = detector_slug(
        detector_label
    )

    out_dir = (
        OUTPUT_ROOT
        /
        slug
        /
        clip[
            "clip_id"
        ]
    )

    out_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    summary_path = (
        out_dir
        /
        "summary.json"
    )

    if (
        RESUME
        and
        summary_path.is_file()
    ):
        existing = json.loads(
            summary_path.read_text()
        )

        if (
            existing.get(
                "protocol_sha256"
            )
            ==
            PROTOCOL_SHA256
        ):
            print(
                clip[
                    "clip_id"
                ],
                detector_label,
                ": REUSE FP-MAFT result"
            )

            return existing

    fps = float(
        clip[
            "fps"
        ]
    )

    # Exactly the same temporal lock rule for both detectors.
    lock_frame = min(
        int(
            clip[
                "n_frames"
            ]
        ) - 2,
        max(
            0,
            int(
                round(
                    BURN_IN_SECONDS
                    *
                    fps
                )
            )
            -
            1
        )
    )

    burnin_frames = (
        lock_frame + 1
    )

    # --------------------------------------------------------
    # Temporal burn-in.
    # --------------------------------------------------------
    (
        tracklets,
        burnin_assignments,
        max_gap_frames
    ) = (
        build_burnin_tracklets(
            clip,
            raw_cache,
            CFG,
            lock_frame
        )
    )

    selected = (
        select_fixed_seed_tracklets(
            tracklets,
            lock_frame,
            N_FISH,
            max_gap_frames
        )
    )

    (
        burnin_all_df,
        selected_df
    ) = burnin_tables(
        tracklets,
        selected,
        lock_frame,
        burnin_frames
    )

    burnin_all_df.to_csv(
        out_dir
        /
        "burnin_tracklets.csv",
        index=False
    )

    selected_df.to_csv(
        out_dir
        /
        "selected_seed_tracklets.csv",
        index=False
    )

    burnin_assignments.to_csv(
        out_dir
        /
        "burnin_assignments.csv",
        index=False
    )

    # --------------------------------------------------------
    # SAM2 state.
    # --------------------------------------------------------
    with torch.inference_mode():
        sam_state = (
            sam2_model.init_state(
                video_path=
                    str(
                        clip[
                            "frames_dir"
                        ]
                    ),

                offload_video_to_cpu=
                    True,

                offload_state_to_cpu=
                    False,

                async_loading_frames=
                    False
            )
        )

    memory = OcclusionMemory(
        predictor=
            sam2_model,

        state=
            sam_state,

        cfg=
            CFG,

        width=
            clip[
                "width"
            ],

        height=
            clip[
                "height"
            ],

        n_frames=
            clip[
                "n_frames"
            ],

        amp_dtype=
            AMP_DTYPE
    )

    tracker = (
        FixedPopulationMAFT(
            cfg=
                CFG,

            device=
                DEVICE,

            memory=
                memory,

            n_fish=
                N_FISH
        )
    )

    init_events = (
        tracker.initialize_from_tracklets(
            selected,
            lock_frame
        )
    )

    # --------------------------------------------------------
    # Result containers.
    # --------------------------------------------------------
    track_rows = []
    frame_rows = []
    event_rows = []
    memory_rows = []

    for e in init_events:
        event_rows.append({
            "frame":
                int(
                    lock_frame
                ),
            **e
        })

    writer = None

    if SAVE_PREVIEWS:
        writer = cv2.VideoWriter(
            str(
                out_dir
                /
                "preview_contours.mp4"
            ),

            cv2.VideoWriter_fourcc(
                *"mp4v"
            ),

            fps,

            (
                int(
                    clip[
                        "width"
                    ]
                ),

                int(
                    clip[
                        "height"
                    ]
                )
            )
        )

    # --------------------------------------------------------
    # Lock-frame state.
    # --------------------------------------------------------
    lock_img = cv2.imread(
        str(
            clip[
                "frame_paths"
            ][
                lock_frame
            ]
        )
    )

    visible = [
        t
        for t in tracker.tracks
        if (
            t.lost == 0
            and
            t.state == "confirmed"
        )
    ]

    frame_rows.append({
        "frame":
            int(
                lock_frame
            ),

        "time_s":
            float(
                lock_frame
                /
                fps
            ),

        "detections":
            int(
                len(
                    raw_to_detections(
                        lock_img,
                        raw_cache[
                            lock_frame
                        ],
                        CFG
                    )
                )
            ),

        "visible_ids":
            int(
                len(
                    visible
                )
            ),

        "latent_ids":
            int(
                N_FISH
                -
                len(
                    visible
                )
            ),

        "memory_tracks":
            0,

        "bridge_tracks":
            0,

        "extra_detections":
            0,

        "complement_recoveries":
            0,
    })

    for t in visible:
        track_rows.append({
            "frame":
                int(
                    lock_frame
                ),

            "time_s":
                float(
                    lock_frame
                    /
                    fps
                ),

            "track_id":
                int(
                    t.track_id
                ),

            "cx":
                float(
                    t.cx
                ),

            "cy":
                float(
                    t.cy
                ),

            "source":
                str(
                    t.last_source
                ),

            "lost":
                int(
                    t.lost
                ),
        })

    if writer is not None:
        canvas = (
            lock_img.copy()
        )

        for t in visible:
            draw_track_mask(
                canvas,
                t,
                "FID"
            )

        cv2.putText(
            canvas,
            (
                f"LOCK @ {lock_frame/fps:.2f}s | "
                f"fixed={N_FISH} | "
                f"visible={len(visible)} | "
                f"latent={N_FISH-len(visible)}"
            ),
            (
                10,
                28
            ),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (
                255,
                255,
                255
            ),
            2,
            cv2.LINE_AA
        )

        writer.write(
            canvas
        )

        cv2.imwrite(
            str(
                out_dir
                /
                "seed_lock_contours.jpg"
            ),
            canvas
        )

    # --------------------------------------------------------
    # Main tracking AFTER the common 2-s lock.
    # --------------------------------------------------------
    t0 = time.time()

    for fi in range(
        lock_frame + 1,
        int(
            clip[
                "n_frames"
            ]
        )
    ):
        frame = cv2.imread(
            str(
                clip[
                    "frame_paths"
                ][
                    fi
                ]
            )
        )

        if frame is None:
            raise RuntimeError(
                f"Unreadable frame {fi}"
            )

        detections = (
            raw_to_detections(
                frame,
                raw_cache[
                    fi
                ],
                CFG
            )
        )

        visible,events,accepted,memlogs = (
            tracker.update(
                fi,
                frame,
                detections
            )
        )

        active_memory = (
            memory.active_ids(
                fi
            )
        )

        bridge_ids = {
            int(
                t.track_id
            )
            for t in visible
            if (
                getattr(
                    t,
                    "last_source",
                    ""
                )
                ==
                "PREDICTIVE_BRIDGE"
            )
        }

        extra_this_frame = sum(
            1
            for e in events
            if (
                e.get(
                    "event"
                )
                ==
                "EXTRA_DETECTION_IGNORED"
            )
        )

        complement_this_frame = sum(
            1
            for e in events
            if (
                e.get(
                    "event"
                )
                ==
                "COMPLEMENT_RECOVERY"
            )
        )

        frame_rows.append({
            "frame":
                int(
                    fi
                ),

            "time_s":
                float(
                    fi
                    /
                    fps
                ),

            "detections":
                int(
                    len(
                        detections
                    )
                ),

            "visible_ids":
                int(
                    len(
                        visible
                    )
                ),

            "latent_ids":
                int(
                    N_FISH
                    -
                    len(
                        visible
                    )
                ),

            "memory_tracks":
                int(
                    len(
                        active_memory
                    )
                ),

            "bridge_tracks":
                int(
                    len(
                        bridge_ids
                    )
                ),

            "extra_detections":
                int(
                    extra_this_frame
                ),

            "complement_recoveries":
                int(
                    complement_this_frame
                ),
        })

        for e in events:
            event_rows.append({
                "frame":
                    int(
                        fi
                    ),
                **e
            })

        for m in memlogs:
            memory_rows.append({
                "frame":
                    int(
                        fi
                    ),
                **m
            })

        for t in visible:
            track_rows.append({
                "frame":
                    int(
                        fi
                    ),

                "time_s":
                    float(
                        fi
                        /
                        fps
                    ),

                "track_id":
                    int(
                        t.track_id
                    ),

                "cx":
                    float(
                        t.cx
                    ),

                "cy":
                    float(
                        t.cy
                    ),

                "source":
                    str(
                        getattr(
                            t,
                            "last_source",
                            ""
                        )
                    ),

                "lost":
                    int(
                        t.lost
                    ),
            })

        if writer is not None:
            canvas = (
                frame.copy()
            )

            for t in visible:
                if (
                    t.track_id
                    in active_memory
                ):
                    prefix = "FMID"

                elif (
                    t.track_id
                    in bridge_ids
                ):
                    prefix = "FBID"

                elif (
                    getattr(
                        t,
                        "last_source",
                        ""
                    )
                    ==
                    "COMPLEMENT_REID"
                ):
                    prefix = "FCID"

                else:
                    prefix = "FID"

                draw_track_mask(
                    canvas,
                    t,
                    prefix
                )

            cv2.putText(
                canvas,
                (
                    f"fixed={N_FISH} | "
                    f"visible={len(visible)} | "
                    f"latent={N_FISH-len(visible)} | "
                    f"complement={complement_this_frame}"
                ),
                (
                    10,
                    28
                ),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65,
                (
                    255,
                    255,
                    255
                ),
                2,
                cv2.LINE_AA
            )

            writer.write(
                canvas
            )

    runtime_s = (
        time.time()
        -
        t0
    )

    if writer is not None:
        writer.release()

    tracks_df = pd.DataFrame(
        track_rows
    )

    frames_df = pd.DataFrame(
        frame_rows
    )

    events_df = pd.DataFrame(
        event_rows
    )

    memory_df = pd.DataFrame(
        memory_rows
    )

    episode_df = pd.DataFrame(
        memory.event_log
    )

    # --------------------------------------------------------
    # Diagnostics.
    # --------------------------------------------------------
    observed_ids = set(
        tracks_df[
            "track_id"
        ]
        .astype(
            int
        )
        .unique()
    )

    # Some fixed identities can remain latent for the entire
    # post-lock window. Identity existence is checked from tracker
    # state rather than only observed rows.
    fixed_ids = {
        int(
            t.track_id
        )
        for t in tracker.tracks
    }

    if fixed_ids != set(
        range(
            1,
            N_FISH + 1
        )
    ):
        raise RuntimeError(
            f"Invalid fixed ID set: {sorted(fixed_ids)}"
        )

    if (
        frames_df[
            "visible_ids"
        ]
        >
        N_FISH
    ).any():
        raise RuntimeError(
            "Population constraint violated."
        )

    summary = {
        "protocol_sha256":
            PROTOCOL_SHA256,

        "method":
            METHOD_NAME,

        "clip_id":
            clip[
                "clip_id"
            ],

        "session":
            clip[
                "session"
            ],

        "detector":
            detector_label,

        "n_fish_fixed":
            N_FISH,

        "unique_fixed_ids":
            int(
                len(
                    fixed_ids
                )
            ),

        "unique_ids_observed_post_lock":
            int(
                len(
                    observed_ids
                )
            ),

        "lock_frame":
            int(
                lock_frame
            ),

        "lock_time_s":
            float(
                lock_frame
                /
                fps
            ),

        "burnin_frames":
            int(
                burnin_frames
            ),

        "burnin_total_tracklets":
            int(
                len(
                    tracklets
                )
            ),

        "burnin_selected_min_hits":
            int(
                selected_df[
                    "hits"
                ].min()
            ),

        "burnin_selected_median_hits":
            float(
                selected_df[
                    "hits"
                ].median()
            ),

        "burnin_selected_mean_coverage":
            float(
                selected_df[
                    "coverage"
                ].mean()
            ),

        "burnin_selected_max_last_gap":
            int(
                selected_df[
                    "last_gap"
                ].max()
            ),

        "frames_evaluated":
            int(
                len(
                    frames_df
                )
            ),

        "mean_detections":
            float(
                frames_df[
                    "detections"
                ].mean()
            ),

        "mean_visible_ids":
            float(
                frames_df[
                    "visible_ids"
                ].mean()
            ),

        "mean_latent_ids":
            float(
                frames_df[
                    "latent_ids"
                ].mean()
            ),

        "fraction_all_30_visible":
            float(
                (
                    frames_df[
                        "visible_ids"
                    ]
                    ==
                    N_FISH
                ).mean()
            ),

        "fraction_any_latent":
            float(
                (
                    frames_df[
                        "latent_ids"
                    ]
                    >
                    0
                ).mean()
            ),

        "complement_recoveries":
            event_count(
                events_df,
                "COMPLEMENT_RECOVERY"
            ),

        "standard_reactivations":
            event_count(
                events_df,
                "REACTIVATION"
            ),

        "bridge_updates":
            event_count(
                events_df,
                "PREDICTIVE_BRIDGE_UPDATE"
            ),

        "extra_detections_ignored":
            event_count(
                events_df,
                "EXTRA_DETECTION_IGNORED"
            ),

        "birth_events_after_lock":
            event_count(
                events_df,
                "BIRTH_CONFIRMED"
            ),

        "expired_ids":
            event_count(
                events_df,
                "TRACK_EXPIRED"
            ),

        "memory_frame_fraction":
            float(
                (
                    frames_df[
                        "memory_tracks"
                    ]
                    >
                    0
                ).mean()
            ),

        "bridge_frame_fraction":
            float(
                (
                    frames_df[
                        "bridge_tracks"
                    ]
                    >
                    0
                ).mean()
            ),

        "complement_frame_fraction":
            float(
                (
                    frames_df[
                        "complement_recoveries"
                    ]
                    >
                    0
                ).mean()
            ),

        "tracker_runtime_s":
            float(
                runtime_s
            ),

        "tracker_only_fps":
            float(
                max(
                    0,
                    len(
                        frames_df
                    )
                    -
                    1
                )
                /
                max(
                    runtime_s,
                    1e-9
                )
            ),
    }

    if (
        summary[
            "unique_fixed_ids"
        ]
        !=
        N_FISH
    ):
        raise RuntimeError(
            "Fixed population size changed."
        )

    if (
        summary[
            "birth_events_after_lock"
        ]
        != 0
    ):
        raise RuntimeError(
            "Birth occurred after population lock."
        )

    if (
        summary[
            "expired_ids"
        ]
        != 0
    ):
        raise RuntimeError(
            "A fixed identity expired."
        )

    tracks_df.to_csv(
        out_dir
        /
        "tracks.csv",
        index=False
    )

    frames_df.to_csv(
        out_dir
        /
        "frames.csv",
        index=False
    )

    events_df.to_csv(
        out_dir
        /
        "events.csv",
        index=False
    )

    memory_df.to_csv(
        out_dir
        /
        "memory_updates.csv",
        index=False
    )

    episode_df.to_csv(
        out_dir
        /
        "memory_events.csv",
        index=False
    )

    summary_path.write_text(
        json.dumps(
            summary,
            indent=2
        )
    )

    try:
        sam2_model.reset_state(
            sam_state
        )
    except Exception:
        pass

    del tracker
    del memory
    del sam_state

    gc.collect()
    torch.cuda.empty_cache()

    return summary


def probe_video(path):
    cap = cv2.VideoCapture(str(path))

    if not cap.isOpened():
        raise RuntimeError(f"Could not open {path}")

    fps = float(cap.get(cv2.CAP_PROP_FPS))
    n_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    cap.release()

    duration = (
        n_frames / fps
        if fps > 0
        else np.nan
    )

    return {
        "fps": fps,
        "n_frames": n_frames,
        "width": width,
        "height": height,
        "duration_s": duration,
    }


def create_trail_overlay_video(
    preview_path,
    tracks_csv,
    summary_json,
    output_path,
    trail_length=45
):
    tracks = pd.read_csv(
        tracks_csv
    )

    summary_local = json.loads(
        Path(summary_json).read_text()
    )

    lock_frame = int(
        summary_local["lock_frame"]
    )

    cap = cv2.VideoCapture(
        str(preview_path)
    )

    if not cap.isOpened():
        raise RuntimeError(
            f"Could not open preview: {preview_path}"
        )

    fps = float(
        cap.get(cv2.CAP_PROP_FPS)
    )

    width = int(
        cap.get(cv2.CAP_PROP_FRAME_WIDTH)
    )

    height = int(
        cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
    )

    writer = cv2.VideoWriter(
        str(output_path),
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps,
        (width,height)
    )

    histories = defaultdict(
        lambda: deque(maxlen=int(trail_length))
    )

    preview_index = 0

    while True:

        ok,frame = cap.read()

        if not ok:
            break

        original_frame = (
            lock_frame
            +
            preview_index
        )

        rows = tracks[
            tracks["frame"]
            ==
            original_frame
        ]

        for _,r in rows.iterrows():

            tid = int(
                r["track_id"]
            )

            point = (
                int(round(r["cx"])),
                int(round(r["cy"]))
            )

            histories[tid].append(
                point
            )

        for tid,hist in histories.items():

            if len(hist) < 2:
                continue

            color = id_color_bgr(
                tid
            )

            pts = np.asarray(
                list(hist),
                dtype=np.int32
            ).reshape(
                -1,
                1,
                2
            )

            cv2.polylines(
                frame,
                [pts],
                False,
                color,
                2,
                lineType=cv2.LINE_AA
            )

        cv2.putText(
            frame,
            (
                f"FP-MAFT + YOLO26 | "
                f"t={(original_frame/clip['fps']):.2f}s"
            ),
            (
                10,
                height - 14
            ),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (255,255,255),
            2,
            cv2.LINE_AA
        )

        writer.write(
            frame
        )

        preview_index += 1

    cap.release()
    writer.release()
