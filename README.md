# Face Shield

Desktop GUI (Tkinter/CustomTkinter) that applies adversarial perturbations to
images and video to resist facial recognition and unauthorized AI model
training. Research/privacy tool, not a production service — no network
component, everything runs locally.

## What it does

Three tabs in `main.py`:

- **Digital Protection** — load a photo, apply imperceptible adversarial
  noise to detected face regions (or the whole image), save the result.
- **Printable Pattern** — generate a wearable adversarial pattern (glasses
  frame, patch, or full body panel) as a PNG or print-ready PDF.
- **Content Protection** — add a QR-code watermark and/or "training poison"
  noise to an image or video, to degrade any model trained on scraped copies.

## How the protection works (`adversarial_engine.py`)

- **Face evasion**: PGD (Projected Gradient Descent) attack against FaceNet
  (`facenet_pytorch`, InceptionResnetV1 pretrained on VGGFace2) as a surrogate
  model. Maximizes the angular distance between the original and perturbed
  face embeddings, within an ε-ball so the noise stays imperceptible.
  Adversarial examples transfer across models only partially: against ArcFace
  (a model the noise never saw) it lowers same-person matching but does not stop
  identification — see **Measured** below. It is not a guarantee of privacy.
- **Wearable patterns**: Adam-optimized patch that pushes its own FaceNet
  embedding as far as possible from any identity cluster. A separate body-patch
  mode targets Faster R-CNN (ResNet50-FPN v2) person detection instead, based
  on Thys et al. 2019 ("Fooling automated surveillance cameras").
  **Not empirically tested against a real camera or printed pattern** — only
  optimized/measured in tensor space.
- **Training poison**: error-maximizing PGD attack against a plain ResNet-50,
  based on Huang et al. 2021 ("Unlearnable Examples"). Intended to corrupt
  gradients if the image is scraped and used for training — not verified
  end-to-end against an actual training run.

## Setup

```bash
python -m venv .venv
source .venv/bin/activate                     # Windows: .venv\Scripts\activate
pip install --upgrade pip setuptools wheel
pip install Pillow numpy customtkinter tqdm requests
pip install torch torchvision                 # CUDA build by default
pip install facenet-pytorch --no-deps
pip install qrcode opencv-python              # needed for the Content Protection tab
```

For CPU-only (smaller download), replace the torch line with:
```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
```

FaceNet weights (~90 MB) download automatically on first use. Everything is
lazy-loaded — launching the app doesn't pull any models until you actually
apply a protection.

## Running

```bash
python main.py
```

## Testing

```bash
python test_engine.py
```

Downloads a public-domain portrait from Wikimedia, applies protection, and
reports faces detected, before/after cosine similarity, pixel-difference
stats, and PSNR (>40 dB = imperceptible to the eye). Saves
`original.png`/`protected.png`/`diff_amplified.png` for visual inspection.
There's no unit test suite for the GUI or most engine methods; `test_load.py`
is a smoke test that the model weights load on current PyTorch.

### Measured: does the noise transfer? (`eval_transfer.py`)

```bash
pip install insightface onnxruntime opencv-python-headless
python eval_transfer.py PHOTO_DIR 0.05 0.10 0.15     # PHOTO_DIR: read-only, unlabelled photos
```

Held-out recognizer: ArcFace (`insightface` buffalo_l). Faces are clustered by identity;
"matched" is the share of same-person pairs above the 1%-false-match threshold. Run
2026-12-18 on 77 faces of two people (52 photos); JPEG q85 re-compression made no difference:

| Epsilon | PSNR | Same-person pairs matched | 2-way identification |
|---|---|---|---|
| none | – | 90.3% | 100% |
| 0.05 (default) | 42.6 dB | 55.1% | 100% |
| 0.10 | 38.0 dB | 37.4% | 100% |
| 0.15 | 35.1 dB | 26.7% (6 of 77 faces no longer detected) | 95.8% |

Random noise of the same magnitude leaves matching at 84-89%, so the drop is the adversarial
pattern. Small sample (two people), one held-out model, PSNR plus one eyeballed sample (the
owner found 0.10 starts to look off, so 0.05 is the default; 0.10 and above are visible). An earlier version of this table was wrong: PGD started at the
original image where the gradient is zero, so most faces got no noise at all (fixed by a random start).
Takeaway: it clearly weakens pair matching, but someone holding a gallery of other photos of you can still pick you out (2-way identification stayed ~100%).

## Known gaps

- Validated against one held-out model (ArcFace) on a small sample; not against
  commercial face-ID services. Protection is partial (see **Measured**).
- Wearable patterns (glasses/patch/body) are optimized and saved, but never
  tested against a live camera or an actual printout.
- Video output drops audio (`protect_video`); re-mux with ffmpeg if needed —
  see the note in `adversarial_engine.py`.
