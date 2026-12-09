import os, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "bench"))
import numpy as np
import pytest


@pytest.fixture(scope="session")
def speech():
    """(pcm int16, sr, phoneme events) for 'What company do you work for?'-style answer."""
    try:
        from espeak_truth import synth
    except OSError:
        pytest.skip("libespeak-ng not installed (test speech source)")
    return synth("I work for CNC Insight. We help machine shops run smarter, every single day.")


def make_engine(seed=7, renderer=None, **kw):
    from chip_face import FaceEngine, EngineConfig
    from chip_face.render import ProceduralRenderer, StillRenderer
    r = renderer or ProceduralRenderer(640, 360)
    still = StillRenderer.from_renderer(ProceduralRenderer(640, 360))
    model = os.path.join(ROOT, "models", "visemes_espeak.npz")
    cfg = EngineConfig(seed=seed, viseme_model=model if os.path.exists(model) else None, **kw)
    return FaceEngine(r, cfg, still_renderer=still)


def run_frames(e, t0, t1, fps=25, render=False):
    out = []
    k0, k1 = int(round(t0 * fps)), int(round(t1 * fps))
    for k in range(k0, k1):
        t = k / fps
        if render:
            rgb, p = e.render(t)
        else:
            p = e.frame(t)
        out.append((t, p))
    return out
