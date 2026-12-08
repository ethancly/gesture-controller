# gesture-controller

Real-time hand-pose recognition from a laptop webcam. MediaPipe finds 21 hand landmarks per frame; a small PyTorch network classifies the hand as **peace, fist, thumbs up, open palm, or other**, with smoothing and a confidence threshold so the live label stays stable.

<!-- demo GIF goes here once recorded:  ![demo](results/demo.gif) -->

I'm a data science student at UCSD, and I wanted to learn ML by building something I could physically interact with, rather than just analysis in a notebook. I've seen computer vision demos on TikTok and demos of hand-gesture controlled spells in magic games, so I wanted to see what the beginning stages of such projects would look like. The biggest surprise was that feature engineering mattered more than the neural network.

## How it works

```
webcam frame
  → MediaPipe Hand Landmarker      21 landmarks × (x, y, z)
  → flatten                        63 numbers
  → normalize                      wrist at origin, scaled by palm length
  → MLP (63 → 64 → 32 → 5)         class probabilities
  → average over last 8 frames     smoothing
  → threshold at 0.70              otherwise "uncertain"
```

MediaPipe does the computer vision. Everything after the landmarks is this project: the dataset, the features, the models, and the evaluation.

## Dataset

I recorded my own data with `record.py`: pick a label, hold the pose while moving and rotating the hand, and every third frame is saved.

- **3,013 samples** from **38 recording sessions**, one hand, one person
- Classes: fist 614, open palm 584, other 761, peace 704, thumbs up 350
- `other` covers near-misses (pointing, three fingers, half-closed hand, resting hand) so the model has an explicit "none of these" option instead of forcing every hand into one of the four poses

## Evaluation setup

**Split by session, not by row.** Consecutive frames are nearly identical, so a random row split puts near-duplicates in both train and test. Each label's most recent recording session is held out as the test set (478 rows, 16%), and those sessions deliberately include harder angles (back of hand, sideways, knuckles toward the camera).

The session split also caught data problems. On an early version of the dataset, two entire test sessions were misclassified. One was a recording that kept running after I thought I'd stopped it, and the other contained the only sideways open palms in the dataset. A random split would have mixed those frames into training and hidden both problems.

On the final data, kNN scores 99.2% with a random row split and 97.7% with the session split.

## Results

Test accuracy on held-out sessions:

| Model | Raw landmarks | Normalized |
|---|---|---|
| Majority class | 18.8% | 18.8% |
| kNN (k=5) | 69.2% | **97.7%** |
| Logistic regression | 79.3% | 95.2% |
| PyTorch MLP | n/a | 87.4% (84–93% across 5 seeds) |

**Normalization was the biggest win.** Raw coordinates encode where the hand is on screen and how close it is to the camera, not its shape. In one check, the same hand held near the camera measured about 3.6× larger in raw coordinates than when held far away. Translating to the wrist and dividing by palm length took kNN from 69% to 98%.

**Simple models beat the neural network here.** The MLP reaches about 99% on training data but about 88% on held-out sessions, so it overfits. With about 2,500 training rows and features that already separate the classes well, nearest-neighbor lookup works better. The MLP's advantage is a small fixed-size model (6,341 parameters) with constant-time inference, which is why the live demo uses it. Closing the gap would need a separate validation split for tuning (dropout, weight decay, network size), not tuning against the test set.

![training curves](results/training_curves.png)

| Baselines | MLP |
|---|---|
| ![baselines](results/confusion_baselines.png) | ![mlp](results/confusion_mlp.png) |

## Known limitations

- **Fist vs. thumbs up with knuckles facing the camera.** From the front, the only difference is where the thumb sits in depth, and MediaPipe's z estimate from a single camera is the weakest of the three coordinates.
- **Back-of-hand peace** is sometimes labeled `other`.
- **One person, one room, one lighting setup.** Untested on other people's hands.
- **Needs reasonable lighting.** In a dark room MediaPipe finds no hand, so the classifier never runs.
- Normalization handles position and scale but not rotation.

## Possible next steps

- Rotate each hand into a canonical orientation (for example, wrist→middle-knuckle pointing up) before classifying
- Add a validation split and tune the MLP's regularization
- Classify short sequences of frames to recognize motion (swipes) instead of static poses

## Running it

Requires Python 3.12+ and [uv](https://docs.astral.sh/uv/).

```bash
uv sync

# MediaPipe's hand landmark model (not included in the repo)
curl -L -o models/hand_landmarker.task \
  https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task

uv run python live.py          # live demo with the included trained model (q to quit)
uv run python live.py --gif    # same, and saves the last ~10 s to results/demo.gif
```

Reproducing the results:

```bash
uv run python baselines.py     # session split + baseline accuracies
uv run python evaluate.py      # confusion matrices, precision/recall
uv run python train.py         # trains the MLP, writes models/ and results/
uv run python record.py        # record more data (1–5 pick a label, space stops, q quits)
```

## Files

| File | Purpose |
|---|---|
| `skeleton.py` | Webcam + landmark drawing; shared camera and feature helpers |
| `record.py` | Labeled data recorder → `data/samples.csv` |
| `features.py` | Position/scale normalization used by training and live prediction |
| `baselines.py` | Session-based split, majority/kNN/logistic-regression baselines |
| `evaluate.py` | Confusion matrices, precision and recall |
| `train.py` | PyTorch MLP training loop, curves, saved model |
| `live.py` | Real-time prediction with smoothing and a confidence threshold |
