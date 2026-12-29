# Training

Training code for the two models of [photo-upright](../README.md). The models themselves are in their releases, [lite](https://github.com/woodychow/photo-upright/releases/tag/model-v0.1.0-alpha) and [full](https://github.com/woodychow/photo-upright/releases/tag/model-full-v0.1.1-alpha), with the author and licence of each training photo. A model predicts how many 90° counter-clockwise turns $u \in \{0, 1, 2, 3\}$ a cropped positive image needs in its current display geometry to stand upright.

`prepare_orient_corpus.py` collects the photos, `train_orient_model.py` trains, calibrates and exports the lite model, and `train_full_model.py` does the same for the full one. This page describes the lite model, and [the full model](#the-full-model) has its own section. The training images and the teacher weights are not included.

---

## 1. Quick Reproduction

The scripts use NegPy's own film conversion, so run them with `uv` from the root of a NegPy checkout that has Auto Orient. `$ORIENT` is this folder:

```bash
uv run --with pyarrow python $ORIENT/prepare_orient_corpus.py \
    --work-dir <folder> \
    --holdout-ids <file with the Open Images test ids you compare models on>

uv run --with torch --with timm --with onnx --with onnxscript \
    python $ORIENT/train_orient_model.py \
    --work-dir <folder> \
    --run v5 \
    --out <new_model.onnx>
```

The released lite model is `v9`. It comes from five runs. Each run after the first adds photos of a kind that the model got wrong, and trains the previous run a little further:

| Run | Added photos | Settings |
|---|---|---|
| `v5` | everything not named below | the command above |
| `v6` | people lying down (`--only-lying`) | `--start-from v5 --lr-scale 0.3 --passes 1 --segments 5 --repeat-lying 4 --seed 43` |
| `v7` | signs and labels in many scripts, and generated lettering (`--fonts`) | `--start-from v6 --lr-scale 0.5 --passes 2 --segments 12 --seed 44` |
| `v8` | photos that `v6` or `v7` was not sure about | `--start-from v7 --lr-scale 0.4 --passes 1.5 --segments 9 --seed 45` |
| `v9` | lying cats, dogs and people, and lettering on everyday things such as coins, dials and packaging | `--start-from v8 --lr-scale 0.4 --passes 1.5 --segments 9 --seed 46` |

`v7`, `v8` and `v9` also use `--fonts`, and `v8` and `v9` are compared with `v6` (`--shipped`). `orient_credits.csv` in the release lists each photo with its split and source. `--add-list` adds Open Images photos from such a list. The photos from Wikimedia Commons were added by hand.

The targets changed after `v6`: photos of lettering and of people lying down no longer use the teacher. A new `v5` or `v6` is therefore not the same as the old one.

*   **Disk and memory**: the photos and their lists take about 15 GB. Training needs about 10 GB of free memory, so run nothing else on the GPU.
*   **Hardware**: Uses Apple Silicon `mps`, NVIDIA `cuda`, or `cpu` automatically, or what `--device` says.
*   **Stopping and resuming**: both scripts carry on where they stopped when started again with the same arguments. Training saves a checkpoint after each segment (10 unless `--segments` says otherwise) in `<folder>/runs/<run>`.
*   **`--out` has no default**, so a run never overwrites the model in use. Release a new one only after comparing the two on photos neither has seen.
*   **A new release**: publish the file under a new name, then set its version, name, size, SHA-256 and temperature in `MODELS` in `python/photo_upright/_model.py`. A new export has its temperature in its weights already, so set 1 there, also when you only want to compare it. Run `download_model()` and the tests, and release the package under a new version.

---

## 2. Datasets and Teachers

### Photos

Every source allows reuse, including commercial use. The `credits*.csv` files in the work folder list the author, title, page and licence of each photo.

| Source | Licence | Count | Role |
|---|---|---|---|
| Open Images V4, train split | CC BY 2.0 | `92,300` | Everyday photos of every kind |
| Open Images, lettering | CC BY 2.0 | `13,100` | Signs, labels, print, coins and dials. About 1,900 show Japanese, Chinese, Korean, Cyrillic, Arabic or Thai. About 1,200 come from [TextOCR](https://textvqa.org/textocr/) |
| Open Images and Wikimedia Commons, people and pets lying down | CC BY, CC0, public domain | `5,000` | People, cats and dogs lying down or asleep. Models that saw few of them turned the head up instead of the photo |
| Open Images, difficult photos | CC BY 2.0 | `4,700` | Photos an earlier model was not sure about. Doubtful labels were checked by eye |
| Open Images, no clear way up | CC BY 2.0 | `500` | Teach the model to leave such photos alone |
| CORD v2 receipts (`naver-clova-ix/cord-v2`) | CC BY 4.0 | `100` | Printed text |
| Poly Haven textures | CC0 | about `350` | Ground, fabric and rock seen from above: examples with no way up |
| Validation photos (Open Images, and 111 pets from Wikimedia Commons) | CC BY, CC0, public domain | `3,400` | Choosing and calibrating the model; never trained on |

Each pass also shows about 6,900 generated pictures (`orient_lettering.py`) in which only the letters show the way up. They use fonts under the SIL Open Font License.

Open Images comes from `https://open-images-dataset.s3.amazonaws.com/{split}/{id}.jpg`, with the lists under `https://storage.googleapis.com/openimages/2018_04/`. People lying down are found through the `Lay` attribute of the V6 relationship lists and the checked V7 image labels (`LAY` and `LYING_LABELS` in the script). `--only-lying` adds just these photos to a folder that already has the rest.

### Teacher Models (Training Only)

| Role | Model | Source | License |
|---|---|---|---|
| **4-Vector Orientation Teacher** | `orientation_model_v2_0.9882.onnx` (`384×384` input) | `https://huggingface.co/DuarteBarbosa/deep-image-orientation-detection` | MIT |
| **Spatial Feature Teacher** | DINOv2 ViT-Small (`vit_small_patch14_dinov2.lvd142m`) | `timm` / Meta AI Research (`LVD-142M`) | Apache-2.0 |
| **Student Backbone Init** | EfficientViT-B1 (`efficientvit_b1.r288_in1k`, natively pretrained at `288×288`) | `timm` / MIT Han Lab (`mit-han-lab/efficientvit`) | Apache-2.0 |

### Labels, Splits and Targets

1. **Rotation labels**: Open Images records how many degrees counter-clockwise each photo has to be turned to stand upright. Photos without that label are skipped; the rest are stored upright.
2. **Photographers**: those behind the `--holdout-ids` photos appear in neither split. Everyday photos: one per photographer in validation, at most two in training. The scripts keep validation and training photographers apart, but 427 validation photographers also took photos that were added for `v9`. Its validation numbers can be slightly too good; the comparison on held-out photos is not affected.
3. **Teacher class order**: `Teacher.calibrate` runs 40 upright photos at all four rotations to map the teacher's outputs to NegPy's counter-clockwise turns.
4. **Soft targets** (`soft_target`), so that hard photos stay in without teaching overconfidence. With `truth` the recorded rotation at 98.5%:

   | Teacher | Target |
   |---|---|
   | agrees with the label | `0.35 teacher + 0.65 truth` |
   | unsure (`max <= 0.5`) | `0.30 uniform + 0.70 truth` |
   | disagrees | `0.15 uniform + 0.85 truth` |
   | not used: lettering, lying people and pets, difficult photos | `truth` |
   | not used: textures, photos with no clear way up | uniform |

   The teacher cannot read, and it likes heads at the top. It would teach the model the mistakes that these photos are there to correct.

---

## 3. Input Contract

Training calls `model_input` in `python/photo_upright/_predict.py` itself, so the two cannot drift apart. A change to that function needs a new model:

* **Tensor shape**: `(batch, 6, 288, 288)` `float32`, input name `"pixel_values"`, output name `"logits"` `(batch, 4)`. `run_model` in `_model.py` passes the batch.
* **Normalization**: ImageNet RGB `mean = (0.485, 0.456, 0.406)`, `std = (0.229, 0.224, 0.225)`.
* **Channels `0..2` (Periphery letterbox)**:
  * Resize `positive_u8` (`BICUBIC`) so `max(nw, nh) == 288`, rounding both `nw` and `nh` to **even** integers: `max(8, min(288, int(round(dim * scale / 2.0)) * 2))`. Even dimensions ensure `(288 - nh) // 2` and `(288 - nw) // 2` pad symmetrically on opposite sides so `rot90` commutes to the exact pixel.
  * Normalize by `(rgb - mean) / std` and place centered on a zero-filled `(288, 288, 3)` array (zeros equal exact `IMAGENET_MEAN` gray).
* **Channels `3..5` (Center fovea)**:
  * Extract the centered square of even side `max(8, min(min(h, w), int(round(min(h, w) * 0.72 / 2.0)) * 2))`, resize (`BICUBIC`) to `(288, 288)`, and normalize by `(rgb - mean) / std`. On a `3:2` frame this gives `2.08×` finer spatial acuity (`3.75×` on `65:24` XPan) for faces, eyes, and text.

### Zero Aspect-Ratio Bias Rule (`_balanced_aspect_crop`)

Consumer datasets contain ~3× more landscape images than portrait images. Letterboxing raw dataset images directly would teach the network that horizontal letterbox bars imply `u in {0, 2}`. During training, `_balanced_aspect_crop` samples an aspect ratio `r in [1.0, 2.6]` (`6×6`, `6×7`, `645`, `35mm`, half-frame, XPan) and chooses landscape (`w/h = r`) vs. portrait (`h/w = r`) with **exact 50/50 probability** on the upright source image before rotating. Letterbox bar orientation therefore carries zero mutual information with `u`. A third of the crops are tight (`52–88%` of the frame); below `75%` the target is softened by `12%`.

### Film-Physics Domain Simulation (`_film_augment`)

Applied on the upright photo *before* building the 4 rotated views:

1. **Tilt (`35%`)**: a few degrees either way (standard deviation `3.5°`, at most `9°`), with the empty corners cut off.
2. **Horizontal mirror (`50%`)**: Permutes the soft target `q` via `[0, 3, 2, 1]`. Never on lettering: a mirrored "b" is a "p" upside down.
3. **Physical negative stretch (`55%`)**: Converts to scene-linear, applies randomized C-41/ECN-2 density spans, orange-mask transmittance multipliers, and scanner flare, then inverts through `negpy_core.log_stretch_u8`.
4. **Thin or dense frames (`18%`)**: a strong gamma, mostly towards dark.
5. **Monochrome B&W conversion (`40%`)**: Collapses channels with NegPy's Adobe RGB luma weights `(0.2974, 0.6273, 0.0753)`.
6. **Directional light leaks (`18%`)**: Adds a quadratic amber/red (or white on B&W) fog ramp from one random edge so edge fog is never mistaken for sky.
7. **Adversarial rebate slivers (`32%`)**: Paints a `1–4%` black (`0.0..0.05`) or blown (`0.93..1.0`) bar on 1–2 random edges so imperfect crops cannot hijack edge gradients.
8. **Optical blur (`24%`) and film grain (`60%`)**; a quarter of the grain is as coarse as pushed film.

---

## 4. Model Architecture and Loss

### `FoveatedD4OrientNet` (`EfficientViT-B1 @ 288×288`)

1. **Backbone**: `EfficientViT-B1` (`efficientvit_b1.r288_in1k`, Multi-Scale Linear Self-Attention in stages 3 & 4; first `3 -> 6` channel stem conv initialized at `0.65 * W_rgb` on periphery channels `0..2` and `0.35 * W_rgb` on fovea channels `3..5`; Stochastic Depth `drop_path_rate = 0.15`).
2. **Multi-scale FPN neck**:
   * `lat4`: `1×1 Conv(c4 -> 72) + BN` on stage-3 `P4` `(18×18)`.
   * `lat5`: `1×1 Conv(c5 -> 72) + BN` on stage-4 `P5` `(9×9)`.
   * `fused = Hardswish(lat4 + UpsampleNearest2x(lat5))` `(72, 18, 18)`.
3. **Mirror-symmetric spatial pyramid**:
   * `AvgPool2d(6, stride=6)` on `fused` -> `(72, 3, 3)` (`[0:6], [6:12], [12:18]`).
   * `MaxPool2d(10, stride=8)` on `fused` -> `(72, 2, 2)` (`[0:10], [8:18]`).
   * `AvgPool2d(3, stride=3)` on `Hardswish(lat5)` -> `(72, 3, 3)` (`[0:3], [3:6], [6:9]`).
   * `MaxPool2d(5, stride=4)` on `Hardswish(lat5)` -> `(72, 2, 2)` (`[0:5], [4:9]`).
4. **Exact $D_4$ dihedral reflection-symmetric head**:
   * Evaluates shared `mlp` (`Dropout(0.30) -> Linear(1872, 208) -> Hardswish -> Dropout(0.15) -> Linear(208, 4)`) on both the pooled grids and their horizontally flipped grids `flip_w(g)`, averaging:
     $$z = \frac{1}{2}\Big(z_{\text{raw}} + z_{\text{mirror}}[:, [0, 3, 2, 1]]\Big)$$
   * Guarantees zero `90°` vs. `270°` bias with zero extra parameters.

### Training Objective

Each photo is trained on in all four CCW rotations `(4, 6, 288, 288)` at once. With $p_r = \mathrm{softmax}(z_r)$ and aligned log-pool $p_{\text{eq}}(u) \propto \exp\!\big(\tfrac{1}{4}\sum_{r=0}^3 \log p_{r, (u - r)\bmod 4}\big)$:

$$\mathcal{L} = 0.55\,D_{\mathrm{KL}}(q \,\|\, p_{\text{eq}}) + 0.30 \cdot \frac{1}{4}\sum_{r=0}^{3} D_{\mathrm{KL}}(S_r q \,\|\, p_r) + 0.15 \cdot \frac{1}{4}\sum_{r=0}^{3} D_{\mathrm{KL}}\!\left(\mathrm{sg}(S_r p_{\text{eq}}) \,\middle\|\, p_r\right) + 0.18\,\mathcal{L}_{\mathrm{DINO}}$$

where $\mathcal{L}_{\mathrm{DINO}}$ is `1 - cosine_similarity` between an auxiliary `1×1 Conv(72 -> 384)` on upright `lat5` `(9×9)` and frozen `DINOv2-Small` patch tokens bilinearly resampled from `(16×16)` to `(9×9)` on non-OOD samples (`dino_proj` is excluded from `model` and never exported). Model weights are tracked with `ModelEmaV3(decay=0.998)`.

A run shows each photo three times (`--passes`) under AdamW, with a 3% warmup and one cosine decay over the whole run. Photos of lying people and pets are seen `--repeat-lying` times per pass, difficult photos `--repeat-hard` times, and text in other scripts than Latin `--repeat-scripts` times.

`--start-from <run>` trains a finished run further, with `--lr-scale 0.3` or so. The finished run is measured first and stays the best one until a segment beats it.

### The full model

`train_full_model.py` trains it on the same input, with the same augmentation and the same way of choosing the segment. What differs:

* **Photos**: the ones of the lite model and `130,773` more everyday photos from Open Images, at most 8 per photographer. Photos by people in the validation set are left out, and so are new ones whose label `v9` and the orientation teacher both contradict in the same way. That makes `246,102` training photos.
* **Network**: DINOv2 ViT-Small (`vit_small_patch14_dinov2.lvd142m`) on channels `0..2` only, resized to `224×224`. The first 4 of its 12 blocks stay fixed, and each earlier block learns `0.75` times as fast as the next. Its `16×16` patches are projected to 96 channels and pooled to a `4×4` average and a `2×2` maximum. Together with the class token and the mean patch they go through one `Linear(256)`, for the picture and its mirror image as in the lite model.
* **Targets**: the recorded rotation, without the teacher.
* **Turns**: two of the four turns of each photo at a time, picked at random. The loss is the same without its DINOv2 part.

```bash
uv run --with torch --with timm --with onnx --with onnxscript \
    python $ORIENT/train_full_model.py \
    --work-dir <folder> --run v10 --passes 2 --segments 10 --seed 47 \
    --repeat-hard 2 --fonts <folder with fonts> --shipped <v9.onnx> \
    --out <new_model.onnx>
```

It took about 4 hours on an M4 Pro.

The export stores the weights of the linear layers transposed (`transpose_weights.py`), so that the model starts quickly on a Mac's GPU. The released `v0.1.1-alpha` is `v0.1.0-alpha` put through that script.

---

## 5. Calibration, Export, and Runtime Inference

1. **Choosing the segment**: after each segment, the validation photos are turned into synthetic negatives and converted by NegPy in three conditions: color, dark grainy B&W, and a tight color crop. The segment with the fewest wrong turns at the shipped model's coverage wins (one that cannot reach that coverage does not count), using the gates in `_predict.py`. Plain accuracy is not used, because it kept rising in earlier runs while wrong turns rose too.
   Photos where the teacher and the shipped model both contradict the label in the same way are left out as mislabeled. This applies only to everyday photos: on lettering and on people lying down, both tend to make the same mistake.
2. **Temperature**: `calibrate` finds two limits in $\tau \in [0.2, 6.0]$. At the cautious limit, the model turns as many frames as the shipped model in each condition. At the bold limit, it makes no more wrong turns than the shipped model in any condition. It uses the geometric mean of the two. The final `Linear(208, 4)` weights and bias are divided by $\tau$ before export.
   Both released models were made bolder afterwards: since 0.2.0 the package divides their answers by the `temperature` in `MODELS`. That is the lowest value with at most 0.5% wrong turns on the validation photos, after the doubtful ones were checked by eye.
   The validation photos have now been used for both choices, so quote accuracy from other photos.
3. **Graph fusion and FP16 storage**: `_export_fp16_fused_onnx` exports opset 17, runs ONNX Runtime `ORT_ENABLE_BASIC` to fold `Conv + BatchNorm`, and converts float32 initializers with `>= 256` elements to `float16` + `Cast(to=FLOAT)` (~9.8 MB on disk; ONNX Runtime constant-folds the casts back to native FP32 SIMD tensors at session startup).
4. **Runtime gates and roll smoothing (`python/photo_upright`)**:
   * **Single frame**: Computes the `C_4` Product-of-Experts distribution `probs` plus normalized inter-view Jensen–Shannon divergence `js_norm`, penalizing confidence via `eff_conf = conf * (1 - 0.45 * js_norm)` and abstaining (`turns_ccw = 0`) when `js_norm > 0.36`, `eff_conf < 0.60`, or `margin < 0.28`.
   * **Multi-frame batch (`smooth_roll`)**: Runs exact Forward–Backward on a leave-one-out 4-state Sticky-HMM (`stay = 0.90`) along scan order in absolute `(base_rotation + u) % 4` coordinates per flip state, tracking 6-frame strip flips while preserving lone confident portrait shots.
   * **Film Mode set wrong (`predict_in_film_mode`, in NegPy)**: when the answer under the set Film Mode is not sure, the film type detected in the scan gets a second try.
