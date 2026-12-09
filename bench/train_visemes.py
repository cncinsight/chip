"""Train the learned viseme model.

Dev box: labels from espeak-ng phoneme events (this script).
Production (L40S box): replace `synth` with Piper + include_alignments=True on
en_US-joe-medium and use chip_face.phonemes.alignment_posteriors(...).argmax(1)
as labels — same features, same model, exact production voice.
"""
import sys, os, itertools, random
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
from espeak_truth import synth, oracle_posteriors
from eval_visemes import SENTENCES, run
from chip_face.audio_features import FeatureStream
from chip_face.learned import LearnedVisemeModel
from chip_face.visemes import NV

SUBJ = ["the spindle", "machine four", "the lathe", "our vertical mill", "the robot cell", "the coolant pump",
        "the tool changer", "the probe", "the bar feeder", "this fixture", "the second shift", "the operator"]
VERB = ["is running", "stopped", "needs a new insert", "finished the batch", "is warming up", "threw an alarm",
        "is waiting on material", "measured within tolerance", "will be down until Monday", "was calibrated"]
TAIL = ["at full speed", "this morning", "about five minutes ago", "on the blue parts", "for job seven twelve",
        "before the break", "with the new program", "after the tool change", "by the front door", "today"]
EXTRA = ["Good morning.", "Thank you.", "Please check the pressure.", "We work for a machine shop.",
         "How can I help you?", "The vise jaws are worn.", "Probe the bore and log the value.",
         "Move the pallet to the washer.", "Should I call maintenance?", "Bob, bring the big boring bar."]


def corpus(n: int, seed: int = 0):
    r = random.Random(seed)
    combos = list(itertools.product(SUBJ, VERB, TAIL))
    r.shuffle(combos)
    out = [f"{a.capitalize()} {b} {c}." for a, b, c in combos[:n]] + EXTRA
    test = set(SENTENCES)
    return [s for s in out if s not in test]


def main(out="models/visemes_espeak.npz", n=260):
    feats, labels = [], []
    r = random.Random(1)
    for i, s in enumerate(corpus(n)):
        va = dict(rate=r.randint(140, 195), pitch=r.randint(35, 60), voice=r.choice(["en-us", "en-us+m3", "en-us+m7"]))
        pcm, sr, ev = synth(s, **va)
        fs = FeatureStream(sr)
        fs.push(pcm)
        fs.close()
        X = fs.matrix()
        _, lab = oracle_posteriors(ev, len(X))
        from chip_face.visemes import V
        feats.append(X)
        labels.append(np.array([V[l] for l in lab]))
    Y = np.concatenate(labels)
    cnt = np.bincount(Y, minlength=NV).astype(np.float32) + 1
    cw = (cnt.sum() / cnt / NV) ** 0.5   # soften class imbalance
    print(f"train: {len(feats)} utterances, {len(Y)} frames")
    m = LearnedVisemeModel(seed=0).fit(feats, labels, epochs=40, class_weight=cw)
    os.makedirs(os.path.dirname(out), exist_ok=True)
    m.save(out)
    print("held-out test sentences (unseen text, default voice):")
    for k, v in run(m).items():
        print(f"  {k:40s} {v}")


if __name__ == "__main__":
    main()
