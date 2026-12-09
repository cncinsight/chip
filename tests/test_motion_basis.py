import numpy as np
from chip_face.params import FaceParams, N_PARAMS
from chip_face.render.liveportrait_adapter import MotionBasis, rotation_matrix, drive_keypoints


def test_basis_recovers_linear_map():
    r = np.random.default_rng(0)
    true = MotionBasis(r.normal(0, 0.01, (len(MotionBasis.EXPR_PARAMS), 63)))
    P = r.uniform(0, 1, (400, N_PARAMS)).astype(np.float32)
    Y = np.stack([true.delta(FaceParams(p)).ravel() for p in P]) + r.normal(0, 1e-4, (400, 63))
    fit = MotionBasis().fit(P, Y)
    assert np.abs(fit.B - true.B).max() < 2e-3


def test_rotation_and_neutral_pose_identity():
    assert np.allclose(rotation_matrix(0, 0, 0), np.eye(3))
    R = rotation_matrix(0.1, -0.2, 0.05)
    assert np.allclose(R @ R.T, np.eye(3), atol=1e-6)
    kp = np.random.default_rng(1).normal(0, 0.3, (21, 3)).astype(np.float32)
    x = drive_keypoints(kp, np.zeros((21, 3)), 1.0, np.zeros(3), (0, 0, 0), MotionBasis(), FaceParams())
    assert np.allclose(x, kp, atol=1e-6), "neutral params must reproduce the source keypoints (identity lock)"
