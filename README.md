# NYU FAMS HRI-CV

Real-time multimodal perception (face emotion, gaze) plus a rule-based **policy layer** for the NYU FAMS Lab. Suitable for laptops (e.g. Mac) for vision + policy, and for **Raspberry Pi** when driving **PCA9685** upper body over I2C. Jetson-class devices are also a reasonable deployment target.

## Quick run (webcam demo)

From the project root, with dependencies installed (`pip install -r requirements.txt`) and a trained emotion checkpoint at `outputs/best_model.pth` (or `best_model.pth` in the project root):

```bash
python3 main.py
```

By default this is **emotion / gaze → policy prompt only** (overlay text). Lower body (``--serial``) and upper body (``--arm-pca9685``) stay **off** until you pass those flags.

Optional flags (see also **`hardware/README.md`**):

```bash
python3 main.py --list-serials
python3 main.py --serial /dev/cu.usbmodemXXXX
python3 main.py --arm-pca9685
```

`main.py` runs **EmotionDetector** + **GazeTracker**, draws non-overlapping overlays, and shows **PolicyEngine** tutor instructions (see `design/Initial-HRI-Prompts.md`). **StudentFaceRecognition** is not used in this entry point.

Teaching / attention hints elsewhere use the same policy: `EmotionDetector.get_teaching_recommendation(...)` and `GazeTracker.get_attention_recommendation(...)` call `instruction_from_perception` with optional fused `gaze_data` / `emotion_data`.

**Embodied actuation (opt-in):** `main.py` calls `actuation_from_perception` **only** when `--serial` and/or `--arm-pca9685` is set, then maps to `ActuationTarget` (Teensy tokens, PCA9685 presets). Otherwise the repo still exposes `actuation_from_perception` for your own scripts. See `src/embodied_policy/emotion_to_position.py`, `pca9685_arm.py`, and `hardware/`.

## Layout

| Path | Role |
|------|------|
| `src/face/` | Emotion detection, gaze tracking, (optional) face ID |
| `src/body/` | YOLO pose + rule-based body cues |
| `src/embodied_policy/` | `PolicyEngine`, `instruction_from_perception`, `policy_context_from_perception`, `emotion_to_position` (actuation + serial helpers), `pca9685_arm` (Pi PCA9685) |
| `hardware/` | Teensy CAN sketch, Pi PCA9685 handshake script, **README** for wiring and CLI |
| `training/` | Train emotion (RAF-DB) and skeleton action (NTU) models |
| `main.py` | Live camera demo (emotion + gaze + policy + optional serial / PCA9685) |

## Pipeline (conceptual)

```
Webcam → EmotionDetector / GazeTracker
              → instruction_from_perception → tutor text (overlay)   [always in main.py]
              → actuation_from_perception → serial / PCA9685        [only if --serial / --arm-pca9685]
```

`PolicyEngine.evaluate` does **not** branch on body pose yet; `PolicyContext.primary_actions` is reserved for future rules.

## Results

Both perception models are trained under `training/`; the plots below are the committed outputs
in `training/results/`.

### Facial expression — MobileNetV3-Large on RAF-DB

**84.6% test accuracy** across 7 classes. Trained with class-weighted loss (`sqrt` mode),
Mixup (α=0.2) / CutMix (α=1.0), label smoothing 0.1, a cosine schedule with 3 warmup epochs,
and EMA (decay 0.998). Per-class recall is logged deliberately — RAF-DB is heavily imbalanced,
and aggregate accuracy hides how Fear and Disgust actually do.

| Training curves | Confusion matrix |
|---|---|
| ![curves](training/results/emotion/training_curves.png) | ![cm](training/results/emotion/confusion_matrix.png) |

### Skeleton action — ST-GCN on NTU RGB+D 60

**82% top-1 on the cross-subject (xsub) validation split**, over 7 tutor-relevant classes
(`sitting_down`, `standing_up`, `clapping`, `studying`, `hand_waving`, `phone_call`,
`playing_with_phone`; NTU's separate *reading* and *writing* classes are merged into `studying`).

NTU's 25-joint skeletons are remapped to a COCO 17-joint layout so the same representation works
with the YOLO11-pose output used at inference time. Input is 9-channel — joint, bone, and motion
streams stacked.

> Reported as validation accuracy, not held-out test: NTU xsub ships a train/val split only, and
> the best checkpoint is selected on that same val split. It is the standard benchmark split, but
> it is not an untouched test set.

| Training curves | Confusion matrix |
|---|---|
| ![curves](training/results/body_language/training_curves.png) | ![cm](training/results/body_language/confusion_matrix.png) |

### Reproducing

```bash
python3 training/emotion/train.py         --config configs/train_config.yaml
python3 training/body_language/train.py   --config configs/body_language_config.yaml
```

Dataset paths, class lists, augmentation and schedule all live in the two YAMLs — nothing is
hard-coded in the training scripts.
