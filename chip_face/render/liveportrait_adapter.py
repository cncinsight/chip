"""Photoreal path: FaceParams -> LivePortrait implicit-keypoint motion -> frame.

STATUS: written against LivePortrait's public wrapper API (KwaiVGI/LivePortrait,
MIT). It has NOT been run here (no GPU, no weights in this container). Pin a
commit and verify the method names marked `# LP-API` on the L40S box before use.
The parts that do not touch LivePortrait (MotionBasis, its fitting and the
pose maths) are pure numpy and are unit-tested.

Why LivePortrait's motion space:
  * identity is fixed by construction: the source portrait's appearance feature
    and canonical keypoints are extracted ONCE per process; every frame only
    changes expression deltas + pose, so it cannot morph into another face;
  * expression is 21 implicit 3D keypoints (exp, 21x3) plus R, t, scale, which
    our 23-dim Facial Action vector maps onto linearly (MotionBasis);
  * official eye/lip retargeting MLPs give clean blink / lip-aperture control;
  * the paper reports ~12.8 ms per frame for warping+decoding on an RTX 4090.

Licensing: LivePortrait code and weights are MIT, but its default face
detector (InsightFace buffalo_l) is non-commercial. CHIP has ONE fixed portrait,
so no detector is needed at runtime: crop the reference once (manually or with
MediaPipe, Apache-2.0) and put the crop box in config.
"""
from __future__ import annotations
import math
import numpy as np
from ..params import FaceParams, N_PARAMS, IDX

N_KP = 21


class MotionBasis:
    """Linear map from FaceParams to LivePortrait expression deltas (21x3).

    exp(p) = exp_source + B^T p   (pose handled separately: head_* -> R, t)

    Fitting (ridge regression) uses calibration pairs (p_i, exp_i - exp_source):
    run LivePortrait's motion extractor on frames of the reference identity (or
    any driver performing labelled visemes / expressions, e.g. the 15 visemes,
    blink, smile, brow raise, furrow), label each frame with its FaceParams, and
    fit. Retargeting is identity-agnostic in LP's canonical space, so a driver
    video of any person can produce the basis.
    """

    EXPR_PARAMS = [n for n in IDX if not n.startswith("head_") and n not in ("gaze_x", "gaze_y", "breath")]

    def __init__(self, B: np.ndarray | None = None):
        self.idx = [IDX[n] for n in self.EXPR_PARAMS]
        self.B = np.zeros((len(self.idx), N_KP * 3), np.float32) if B is None else B.astype(np.float32)

    def fit(self, P: np.ndarray, dexp: np.ndarray, ridge: float = 1e-3) -> "MotionBasis":
        X = P[:, self.idx].astype(np.float64)
        Y = dexp.reshape(len(dexp), -1).astype(np.float64)
        A = X.T @ X + ridge * np.eye(X.shape[1])
        self.B = np.linalg.solve(A, X.T @ Y).astype(np.float32)
        return self

    def delta(self, p: FaceParams) -> np.ndarray:
        return (p.v[self.idx] @ self.B).reshape(N_KP, 3)

    def save(self, path: str) -> None:
        np.savez(path, B=self.B, names=np.array(self.EXPR_PARAMS))

    @classmethod
    def load(cls, path: str) -> "MotionBasis":
        d = np.load(path)
        assert list(d["names"]) == cls.EXPR_PARAMS, "basis was fitted for a different parameter layout"
        return cls(d["B"])


def rotation_matrix(pitch: float, yaw: float, roll: float) -> np.ndarray:
    """Radians -> 3x3 rotation, same convention as LivePortrait's get_rotation_matrix
    (x: pitch, y: yaw, z: roll; R = Rz Ry Rx, applied to row vectors as kp @ R^T)."""
    cx, sx = math.cos(pitch), math.sin(pitch)
    cy, sy = math.cos(yaw), math.sin(yaw)
    cz, sz = math.cos(roll), math.sin(roll)
    Rx = np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]])
    Ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])
    Rz = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]])
    return (Rz @ Ry @ Rx).astype(np.float32)


def drive_keypoints(kp_canonical, exp_source, scale, t_source, pose_source, basis: MotionBasis, p: FaceParams):
    """LivePortrait's driving-keypoint equation with our parameters:
        x_d = scale * (x_c @ R_d^T + exp_d) + t_d
    R_d = R_source * R(head pose offsets), exp_d = exp_source + basis(p)."""
    pitch, yaw, roll = pose_source
    R = rotation_matrix(pitch + p["head_pitch"], yaw + p["head_yaw"], roll + p["head_roll"])
    exp_d = exp_source + basis.delta(p)
    t_d = np.array(t_source, np.float32).copy()
    t_d[0] += p["head_tx"]
    t_d[1] += p["head_ty"]
    return scale * (kp_canonical @ R.T + exp_d) + t_d


class LivePortraitRenderer:  # pragma: no cover - needs GPU + weights
    """Renderer protocol implementation on the L40S. Source features are computed
    once at construction; per frame: params -> keypoints -> stitch/retarget ->
    warp_decode -> paste into a fixed 1280x720 canvas (stable framing)."""

    def __init__(self, portrait_rgb: np.ndarray, crop_box: tuple[int, int, int, int], basis: MotionBasis,
                 lp_config=None, device: str = "cuda", width: int = 1280, height: int = 720):
        import torch
        from src.config.inference_config import InferenceConfig            # LP-API
        from src.live_portrait_wrapper import LivePortraitWrapper           # LP-API
        self.torch = torch
        self.width, self.height = width, height
        self.basis = basis
        self.lp = LivePortraitWrapper(inference_cfg=lp_config or InferenceConfig())  # LP-API
        x0, y0, x1, y1 = crop_box
        self.crop_box = crop_box
        self.canvas = self._fit_canvas(portrait_rgb)
        crop = portrait_rgb[y0:y1, x0:x1]
        import cv2
        crop = cv2.resize(crop, (256, 256), interpolation=cv2.INTER_AREA)
        x = self.lp.prepare_source(crop)                                    # LP-API
        self.f_s = self.lp.extract_feature_3d(x)                            # LP-API
        info = self.lp.get_kp_info(x)                                       # LP-API
        self.kp_c = info["kp"][0].cpu().numpy()
        self.exp_s = info["exp"][0].cpu().numpy()
        self.scale = float(info["scale"][0])
        self.t_s = info["t"][0].cpu().numpy()
        self.pose_s = tuple(math.radians(float(info[k][0])) for k in ("pitch", "yaw", "roll"))
        self.x_s = self.lp.transform_keypoint(info)                         # LP-API

    def _fit_canvas(self, img):
        import cv2
        return cv2.resize(img, (self.width, self.height), interpolation=cv2.INTER_AREA)

    def render(self, p: FaceParams, badge: str | None = None) -> np.ndarray:
        torch = self.torch
        x_d = drive_keypoints(self.kp_c, self.exp_s, self.scale, self.t_s, self.pose_s, self.basis, p)
        x_d = torch.from_numpy(x_d[None]).to(self.x_s.device, self.x_s.dtype)
        # official retargeting for the two signals humans read hardest
        eye_ratio = torch.tensor([[0.38 * (1 - max(p["blink_l"], p["blink_r"]))]], device=x_d.device)
        lip_ratio = torch.tensor([[min(0.55, 0.6 * p["jaw_open"] * (1 - p["lip_close"]))]], device=x_d.device)
        x_d = x_d + self.lp.retarget_eye(self.x_s, eye_ratio).reshape(x_d.shape)   # LP-API
        x_d = x_d + self.lp.retarget_lip(self.x_s, lip_ratio).reshape(x_d.shape)   # LP-API
        x_d = self.lp.stitching(self.x_s, x_d)                              # LP-API
        out = self.lp.warp_decode(self.f_s, self.x_s, x_d)                  # LP-API
        face = self.lp.parse_output(out["out"])[0]                          # LP-API
        return self._paste(face, badge)

    def _paste(self, face, badge):
        import cv2
        x0, y0, x1, y1 = self.crop_box
        sx, sy = self.width / self.canvas.shape[1], self.height / self.canvas.shape[0]
        frame = self.canvas.copy()
        bx0, by0, bx1, by1 = int(x0 * sx), int(y0 * sy), int(x1 * sx), int(y1 * sy)
        frame[by0:by1, bx0:bx1] = cv2.resize(face, (bx1 - bx0, by1 - by0))  # TODO: feathered paste-back mask
        return frame

    def mouth_roi(self, p: FaceParams):
        x0, y0, x1, y1 = self.crop_box
        w, h = x1 - x0, y1 - y0
        return (int(x0 + 0.3 * w), int(y0 + 0.62 * h), int(x0 + 0.7 * w), int(y0 + 0.88 * h))

    def close(self) -> None:
        self.f_s = self.x_s = None
        self.torch.cuda.empty_cache()
