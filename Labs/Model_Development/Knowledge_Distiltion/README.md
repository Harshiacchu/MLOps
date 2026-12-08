# Knowledge Distillation Lab: Extended

| notebook | what it is |
|---|---|
| `Knowledge_Distillation.ipynb` | The original ungraded lab (cats vs dogs, 224×224 CNNs, 5–8 epochs). Left unchanged for reference. |
| `Knowledge_Distillation_Extended.ipynb` | **My extension:** a new dataset, new models, a corrected distillation loss, a seeded comparison against baselines, a capacity study and a serving/performance study. Executed, with outputs saved. |

## What changed compared with the original lab

| | original | extension |
|---|---|---|
| Dataset | cats vs dogs (2 classes, resized to 224×224) | **CIFAR-10** (10 classes, 32×32), fixed stratified split **45k train / 5k validation / 10k test** |
| Augmentation | none | random flip + pad-and-crop, applied in `tf.data` **before** the Distiller, so teacher and student see the same image |
| Teacher | 3-conv CNN, 8 epochs | VGG-style 6-conv CNN with BatchNorm and Dropout, **305k params**, 40 epochs, cosine LR |
| Student | 2-conv CNN | 3-conv CNN with BatchNorm, **24k params (12.5x smaller)**, widths 8 / 16 / 32 for a capacity study |
| `Distiller` | uses `compiled_metrics` (removed in Keras 3), no `call` method | Keras 3 version with metric trackers, `call` (so `evaluate`/`predict` work), log-softmax KL |
| Loss | `α·CE + (1−α)·KL(t/T ‖ s/T)`, **no T² factor**, α=0.05, T=5 hard-coded | Hinton loss **with T²**, unit-tested against NumPy. T and α are **chosen on the validation set** (8-run sweep) |
| Comparison | 1 run each of scratch vs KD, test accuracy only | 4 methods (scratch, **label smoothing**, KD with the original settings, tuned KD) × **3 seeds**, paired differences |
| Metrics | accuracy | accuracy, **NLL**, **calibration (ECE)**, **agreement with the teacher**, params, MACs, epoch time |
| Deployment | `model.save` of SavedModels | `.keras` files plus **TFLite fp32 / dynamic-range / full-int8** exports, with file size and latency measured |
| Testing | none | `src/verify.py` re-checks the split, the loss, every exported model and the reported claims in a fresh process |

## Files

```
Knowledge_Distillation_Extended.ipynb   extension notebook (executed)
src/kd.py               data split, models, Distiller + loss, training loop, metrics, TFLite export, latency
src/experiments.py      all 24 training runs; results are cached in reports/runs/*.json
src/verify.py           independent checks (exit code 1 on failure)
models/                 teacher.keras, student_scratch.keras, kd_student.keras,
                        kd_student_{fp32,dynamic,int8}.tflite, teacher_int8.tflite
reports/                all_student_runs.csv, method_comparison_w16.csv, capacity_gap.csv,
                        serving_metrics.csv, runs/*.json (per-run metrics + history), figures/*.png
```

## How to run

```bash
python3.11 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# optional: train all 24 runs up front, 3 at a time (several hours on a laptop CPU)
python src/experiments.py --jobs 3

# executes the notebook: loads cached runs (or trains any that are missing), writes models/ and reports/
jupyter nbconvert --to notebook --execute --inplace Knowledge_Distillation_Extended.ipynb

# independent check of the exported models and the reported numbers
python src/verify.py
```

The per-run JSON files in `reports/runs/` are committed, so the notebook re-executes in about a minute without retraining. The trained per-run `.keras` files (`models/runs/`) are git-ignored, but the final models in `models/` are committed. Set `KD_FORCE=1` to retrain everything.

## Key results (from the executed notebook)

**1. The original loss has a scaling bug.** Without T², the gradient of the soft-target term shrinks as roughly 1/T²:

| T | 1 | 2 | 4 | 8 | 16 |
|---|---|---|---|---|---|
| soft-gradient norm, original lab (relative to T=1) | 1.00 | 0.33 | 0.088 | 0.022 | 0.005 |
| soft-gradient norm, with T² | 1.00 | 1.32 | 1.41 | 1.39 | 1.38 |

At the original T=5, the soft term's gradient is exactly 1/T² = 1/25 of what it should be. Combined with α=0.05, the teacher's signal ends up about 18x weaker than at T=1.

**2. Choosing T and α (width-16 student, validation set).** Low temperature wins on all three metrics, and high T badly hurts calibration.

| | T=1 | T=2 | T=4 | T=8 |
|---|---|---|---|---|
| val accuracy, α=0.1 | **0.7570** | 0.7444 | 0.7280 | 0.7190 |
| val accuracy, α=0.5 | 0.7530 | 0.7436 | 0.7356 | 0.7312 |
| val ECE, α=0.1 | **0.020** | 0.067 | 0.103 | 0.105 |

Selected: **T=1, α=0.1**.

![sweep](reports/figures/sweep_T_alpha.png)

**3. Fair comparison: width-16 student, 3 seeds, test set (mean ± std)**

The teacher reaches **0.8739** test accuracy.

| method | test accuracy | NLL | ECE | agreement with teacher | s / epoch |
|---|---|---|---|---|---|
| scratch | 0.7465 ± 0.0036 | 0.726 | 0.025 | 0.781 | 13.7 |
| label smoothing (0.1) | 0.7515 ± 0.0024 | 0.788 | 0.117 | 0.787 | 13.3 |
| KD, original lab settings (α=0.05, T=5, no T²) | 0.7408 ± 0.0043 | 0.811 | 0.083 | 0.781 | 25.8 |
| **KD, tuned (α=0.1, T=1, T²)** | **0.7525 ± 0.0017** | **0.710** | **0.015** | **0.794** | 31.4 |

Test-accuracy difference to scratch, paired by seed (percentage points):

| | mean | min | max |
|---|---|---|---|
| label smoothing | +0.50 | −0.01 | +1.04 |
| KD, original settings | **−0.57** | −0.85 | −0.30 |
| **KD, tuned** | **+0.60** | **+0.21** | +1.19 |

- Tuned KD is the **only** method that beats scratch on every seed, and the only one that improves accuracy, NLL *and* calibration together.
- The original lab's settings make the student **worse than not distilling**, and more than 3x worse calibrated.
- Label smoothing recovers most of the accuracy gain without a teacher, but it is the worst-calibrated method. So part of KD's benefit is "soft targets", and KD's informative targets are what keep the student calibrated.
- The gain is small (about +0.6 points), the same size as the seed-to-seed noise, which is why one run (as in the original lab) cannot tell the methods apart.
- Cost: a KD epoch is about 2.3x slower than a scratch epoch, because of the teacher's forward pass.

![methods](reports/figures/method_comparison.png)

**4. Capacity gap (seed 0).** KD stops helping once the student is too small:

| student width | params | teacher / student | scratch | KD | gain (pts) |
|---|---|---|---|---|---|
| 8 | 6,418 | 47.6x | 0.6515 | 0.6491 | −0.24 |
| 16 | 24,346 | 12.5x | 0.7424 | 0.7543 | +1.19 |
| 32 | 94,762 | 3.2x | 0.8154 | 0.8196 | +0.42 |

These are single-seed results, so read them as a trend (the seed noise is about ±0.3 points).

![capacity](reports/figures/capacity_gap.png)

**5. Serving performance (exported models, CIFAR-10 test set)**

| model file | params | MACs | size (KB) | accuracy | ECE | 1-image latency (ms) | batch 256 (ms) |
|---|---|---|---|---|---|---|---|
| teacher.keras | 305,258 | 38.7M | 1,296 | 0.8739 | 0.023 | 0.086 | 31.3 |
| teacher_int8.tflite | 305,258 | 38.7M | 320 | 0.8757 | 0.022 | 0.077 | |
| student_scratch.keras | 24,346 | 2.8M | 152 | 0.7424 | 0.024 | 0.021 | 4.5 |
| kd_student.keras | 24,346 | 2.8M | 152 | 0.7543 | 0.015 | 0.022 | 4.6 |
| kd_student_fp32.tflite | 24,346 | 2.8M | 98 | 0.7543 | 0.015 | 0.021 | |
| kd_student_dynamic.tflite | 24,346 | 2.8M | 32 | 0.7548 | 0.018 | 0.028 | |
| **kd_student_int8.tflite** | 24,346 | 2.8M | **31** | 0.7499 | 0.015 | 0.035 | |

The latency is the median of 300 calls of the TFLite interpreter on one thread. For `.keras` rows it is measured on an fp32 TFLite conversion of the same model. The batch column is a Keras `tf.function` forward pass. All timings are from an Apple-silicon laptop CPU, so they vary between machines and runs.

![serving](reports/figures/serving_tradeoff.png)

### Performance takeaways
- **Distillation buys compute.** The student has 14x fewer MACs. It is about 4x faster on a single image and about 7x faster on a batch, and it gains 1.2 points of accuracy over an identical model trained without the teacher.
- **Quantisation buys storage.** Int8 and dynamic-range TFLite shrink the KD student to about 32 KB, which is **41x smaller than the teacher file**, for under 0.5 points of accuracy. Dynamic-range needs no calibration data and gives almost the same size.
- **int8 is not faster on this CPU.** For a model this small, fp32 XNNPACK kernels beat the int8 path plus its float input/output conversion. Speed-ups from int8 need int8 hardware (phones, MCUs, Edge TPU).
- An int8 teacher is still about 3x the size of the fp32 student's TFLite file (320 vs 98 KB) and about 3.5x slower, while also being 10x larger than the int8 student. Quantisation cannot replace distillation.

## Verification

`python src/verify.py` runs in a fresh process and checks:
- the split sizes, 500 validation images per class, and no train/validation overlap;
- that the distillation loss matches a NumPy reference, and that T² keeps the soft-gradient scale;
- that each of the 7 exported models reproduces its accuracy, NLL, ECE and teacher agreement in `serving_metrics.csv`;
- that the teacher is at least 10x larger and more accurate than the student;
- that int8 costs under 1 point of accuracy, and that the int8 file is more than 10x smaller than the teacher's;
- that the model accepts raw 0–255 pixels;
- that tuned KD beats scratch on average across the 3 seeds.

Current result: **all 20 checks pass.**
