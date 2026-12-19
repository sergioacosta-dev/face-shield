"""eval_transfer.py - does Face Shield's noise transfer to a model it was NOT tuned against?

Held-out recognizer: ArcFace (insightface buffalo_l). The engine tunes against FaceNet.
Usage:  python eval_transfer.py PHOTO_DIR [eps ...]     (default eps: 0.05)

PHOTO_DIR is read-only and need not be labelled: faces are clustered by ArcFace identity and
clusters with >=10 faces count as people. Reports, per eps: faces still detected, same-person
pairs matched at a 1% false-match threshold, 2-way identification, PSNR, plus a control with
random noise of identical per-pixel magnitude. Embeddings are cached in ~/.cache/face-shield-eval.
Needs: pip install insightface onnxruntime opencv-python-headless
"""
import glob, io, pickle, sys
from pathlib import Path
import numpy as np
from PIL import Image, ImageOps
from adversarial_engine import AdversarialEngine

CACHE = Path.home() / ".cache/face-shield-eval"; CACHE.mkdir(parents=True, exist_ok=True)
MAXSIDE, MIN_CLUSTER, CLUSTER_SIM = 1600, 10, 0.45
_app = None

def load(path):
    im = ImageOps.exif_transpose(Image.open(path)).convert("RGB"); im.thumbnail((MAXSIDE, MAXSIDE)); return im

def faces(im):
    import cv2
    global _app
    if _app is None:
        from insightface.app import FaceAnalysis
        _app = FaceAnalysis(name="buffalo_l", providers=["CPUExecutionProvider"]); _app.prepare(ctx_id=-1, det_size=(640, 640))
    return [(f.bbox, f.normed_embedding) for f in _app.get(cv2.cvtColor(np.array(im), cv2.COLOR_RGB2BGR))]

def jpeg(im, q=85):
    b = io.BytesIO(); im.save(b, "JPEG", quality=q); b.seek(0); return Image.open(b).convert("RGB")

def iou(a, b):
    w = max(0, min(a[2], b[2]) - max(a[0], b[0])); h = max(0, min(a[3], b[3]) - max(a[1], b[1])); i = w * h
    return i / ((a[2]-a[0])*(a[3]-a[1]) + (b[2]-b[0])*(b[3]-b[1]) - i + 1e-9)

def emb_for(im, bbox):
    fs = faces(im)
    best = max(fs, key=lambda f: iou(f[0], bbox), default=None)
    return best[1] if best is not None and iou(best[0], bbox) > 0.3 else None

def cluster(photo_dir):
    cache = CACHE / "faces.pkl"
    paths = sorted(p for p in glob.glob(photo_dir + "/*") if p.lower().endswith((".jpg", ".jpeg", ".png")))
    if cache.exists():
        d = pickle.load(open(cache, "rb"))
        if d["paths"] == paths: return d["rows"], d["labels"]
    rows = [(p, bb, e) for p in paths for bb, e in faces(load(p))]
    E = np.array([r[2] for r in rows]); labels = -np.ones(len(rows), int); cents = []
    for k in range(len(rows)):
        sims = [float(E[k] @ c / np.linalg.norm(c)) for c in cents]
        if sims and max(sims) > CLUSTER_SIM:
            j = int(np.argmax(sims)); labels[k] = j; cents[j] = E[labels == j].mean(0)
        else: cents.append(E[k].copy()); labels[k] = len(cents) - 1
    pickle.dump({"paths": paths, "rows": rows, "labels": labels}, open(cache, "wb"))
    return rows, labels

def run(photo_dir, eps_list):
    rows, labels = cluster(photo_dir); E = np.array([r[2] for r in rows]); P = [r[0] for r in rows]
    big = [j for j in np.unique(labels) if (labels == j).sum() >= MIN_CLUSTER]
    print(f"{len(rows)} faces, {len(big)} people with >= {MIN_CLUSTER} faces: {[int((labels == j).sum()) for j in big]}")
    imp = [float(E[a] @ E[b]) for a in range(len(rows)) for b in range(a+1, len(rows)) if labels[a] != labels[b] and P[a] != P[b]]
    thr = float(np.percentile(imp, 99)); print(f"1% false-match threshold {thr:.3f} ({len(imp)} impostor pairs)")
    by_img = {}
    for k in range(len(rows)):
        if labels[k] in big: by_img.setdefault(P[k], []).append(k)
    eng = AdversarialEngine(); rng = np.random.default_rng(0)
    for eps in eps_list:
        recs = {}; psnrs = []
        for p, ks in by_img.items():
            orig = load(p); prot = eng.protect_digital(orig, epsilon=eps)
            d = np.array(prot, float) - np.array(orig, float); psnrs.append(10 * np.log10(255**2 / (np.mean(d**2) + 1e-9)))
            rnd = Image.fromarray(np.clip(np.array(orig, float) + rng.choice([-1, 1], d.shape) * np.abs(d), 0, 255).astype(np.uint8))
            vs = {"protected": prot, "protected+jpeg85": jpeg(prot), "random noise": rnd}
            for k in ks: recs[k] = {v: emb_for(im, rows[k][1]) for v, im in vs.items()}
        print(f"\n=== epsilon {eps}  (median PSNR {np.median(psnrs):.1f} dB) ===")
        print(f"{'variant':18s} detected  genuine pairs matched  2-way ID")
        for v in ["original", "protected", "protected+jpeg85", "random noise"]:
            det = ok = tot = idok = n = 0
            for k in recs:
                n += 1; e = E[k] if v == "original" else recs[k][v]
                if e is None: continue
                det += 1; gal = {c: [j for j in range(len(rows)) if labels[j] == c and P[j] != P[k]] for c in big}
                g = [float(e @ E[j]) for j in gal[labels[k]]]; ok += sum(s > thr for s in g); tot += len(g)
                cen = {c: np.mean([E[j] for j in gal[c]], 0) for c in big}
                idok += max(big, key=lambda c: float(e @ cen[c] / np.linalg.norm(cen[c]))) == labels[k]
            print(f"{v:18s} {det:3d}/{n:<3d}  {ok/tot:7.1%}                 {idok/max(det,1):6.1%}")

if __name__ == "__main__":
    run(sys.argv[1], [float(x) for x in sys.argv[2:]] or [0.05])
