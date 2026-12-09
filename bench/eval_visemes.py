"""Score the audio->viseme->articulator front end against espeak-ng ground truth."""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
from espeak_truth import synth, oracle_posteriors
from chip_face.audio_features import FeatureStream
from chip_face.visemes import VisemeClassifier, Coarticulator, VISEMES, V

SENTENCES = [
    "I work for CNC Insight.",
    "Spindle two is running at eight thousand RPM.",
    "The coolant pressure dropped below the minimum, please check the pump.",
    "Good morning. The Haas mill finished the job about ten minutes ago.",
    "Should we move the fixture to the back table before lunch?",
    "Feed rate override is at one hundred percent.",
    "Please measure the bore with the micrometer, then log it.",
    "Your parts are ready, and the shop floor is clean.",
]

GROUPS = {  # articulatory classes the eye can actually tell apart
    "closed": {"sil", "PP"}, "labiodental": {"FF"}, "rounded": {"ou", "oh", "CH", "RR"},
    "spread": {"ih", "E", "SS"}, "open": {"aa"}, "neutral": {"DD", "kk", "nn", "TH"},
}
G_OF = {v: g for g, vs in GROUPS.items() for v in vs}


def run(clf=None, voice_args=None):
    clf, co = clf or VisemeClassifier(), Coarticulator()
    acc15, accg, frames = 0, 0, 0
    rs = {n: [] for n in ("jaw_open", "lip_close", "lip_round", "lip_spread")}
    pp_hit, pp_tot = 0, 0
    fc_bad, fc_tot = 0, 0
    for s in SENTENCES:
        pcm, sr, ev = synth(s, **(voice_args or {}))
        fs = FeatureStream(sr)
        for i in range(0, len(pcm), sr // 10):
            fs.push(pcm[i:i + sr // 10])
        fs.close()
        P = clf.posteriors(fs.matrix())
        Po, lab = oracle_posteriors(ev, len(P))
        pred = [VISEMES[i] for i in P.argmax(1)]
        speech = [i for i, l in enumerate(lab) if l != "sil"] + [i for i, l in enumerate(lab) if l == "sil"][::4]
        for i in speech:
            frames += 1
            acc15 += pred[i] == lab[i]
            accg += G_OF[pred[i]] == G_OF[lab[i]]
        A = np.array([co.articulate(P, t) for t in range(len(P))])
        Ao = np.array([co.articulate(Po, t) for t in range(len(P))])
        for j, n in enumerate(rs):
            if Ao[:, j].std() > 1e-3:
                rs[n].append(np.corrcoef(A[:, j], Ao[:, j])[0, 1])
        for i, l in enumerate(lab):
            if l not in ("sil", "PP"):
                fc_tot += 1
                fc_bad += A[i, 1] > 0.5
        # bilabial closure recall: every p/b/m must show lip_close > 0.5 within its span +-40 ms
        evs = sorted(ev)
        for k, (t0, ph) in enumerate(evs):
            if ph.strip() in ("p", "b", "m"):
                t1 = evs[k + 1][0] if k + 1 < len(evs) else t0 + 0.08
                a, b = max(0, int(t0 * 100) - 4), min(len(A), int(t1 * 100) + 4)
                pp_tot += 1
                pp_hit += bool((A[a:b, 1] > 0.5).any())
    out = {
        "frames_scored": frames,
        "viseme15_top1": round(acc15 / frames, 3),
        "articulatory_group_top1(6 classes)": round(accg / frames, 3),
        "bilabial_closure_recall": f"{pp_hit}/{pp_tot}",
        "false_closure_rate(non-bilabial speech)": round(fc_bad / fc_tot, 3),
    }
    for n, v in rs.items():
        out[f"r({n}) vs oracle"] = round(float(np.mean(v)), 3)
    return out


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", help="learned model .npz (default: knowledge-based classifier)")
    a = ap.parse_args()
    clf = None
    if a.model:
        from chip_face.learned import LearnedVisemeModel
        clf = LearnedVisemeModel.load(a.model)
    for k, v in run(clf).items():
        print(f"{k:40s} {v}")
