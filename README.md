# FocusLens · Detecting prolonged eye closure

**Computer vision · PyTorch · MediaPipe · ONNX**

A blink and a prolonged closure can look identical in a single frame. I trained a convolutional network to classify eye crops, then used the duration and frequency of closures to flag potential drowsiness.

[**Open the live demo**](https://sanaenajimi.github.io/focuslens_app/) · [Model design](CNN_V2.md) · [Training code](train/train_eye_cnn.py) · [Browser demo source](docs/index.html)

## From a frame to an alert

```mermaid
flowchart TD
  A[Facial landmarks] --> B[Eye crops]
  B --> C[CNN closure score]
  A --> D[Eye aspect ratio]
  C --> E[Temporal analysis]
  D --> E
  E --> F[Closure events and alerts]
```

The CNN is the primary signal when available. The geometric eye aspect ratio (EAR) provides a comparison and fallback; auto mode uses EAR in an uncertainty band around the calibrated CNN threshold. The [temporal module](src/temporal.py) estimates blinks and PERCLOS as the fraction of valid observed frames classified closed. Missing frames are unknown, and a signal-source transition cannot generate a spurious closing velocity. This is a prototype metric, not a clinical drowsiness measure.

## Evaluation

Missing a sustained closure and triggering an alert on a normal blink have different costs. I prioritize closed-eye recall when selecting the threshold. The training script’s 98% recall target is a validation selection criterion. The archived [frame-level test report](train/models/metrics.json) records 96.86% accuracy, 98.08% closed-eye recall, 4.56% false alarms on open eyes and 0.99495 AUROC across 20,333 test images. These are historical model metrics, not newly reproduced results, and are not estimates of driver microsleep detection. The earlier report does not include subject IDs; future training now fails if a subject identifier is missing and records the split IDs.

To compare both detectors on the same annotated clip, use the [benchmark](train/benchmark_ear_vs_cnn.py) with your own video and event labels. Review missed events and false alarms alongside frame-level scores.

```bash
python -m pip install -r requirements.txt
python train/benchmark_ear_vs_cnn.py --video demo.mp4 --truth demo_truth.csv
```

## Explore locally

Serve the browser version from the repository root with `python -m http.server 8000 --directory docs` and open [localhost:8000](http://localhost:8000). The CNN is selected by default after loading; EAR is the fallback. Run temporal regression tests with `node tests/temporal.test.js` or `python -m unittest discover -s tests`. Test while stationary. This research prototype has not been validated as a vehicle safety system.
