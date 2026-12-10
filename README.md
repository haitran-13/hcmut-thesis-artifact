# Thesis artifact: anomaly detection and risk-gated recovery for a UR5e pick-and-place cell

Supplementary code, models and episode logs for the master's thesis on anomaly detection and recovery for a UR5e robot that picks cans from a conveyor, simulated in Webots R2025a (Ho Chi Minh City University of Technology, VNU-HCM).

The system has four modules:

1. **Perception.** A frozen DINOv2 ViT-S/14 encoder (ONNX). Its input is the 140 x 140 crop of the C4 box `109,80,549,520` and its output is a 384-d CLS embedding.
2. **World model.** An RSSM. The anomaly signal is the KL divergence between the posterior and the prior.
3. **Risk.** An ANFIS maps `(KL, x3_std)` to a risk coefficient `alpha` in [0, 1].
4. **Gated residual SAC.** The final action is `a_final = a_base + alpha * delta` with `||delta||_inf <= 0.30`. The gate opens at 0.20 and closes at 0.12. Halt rules: 0.60 for 5 steps (fail-safe) and 0.90 for 8 steps (correcting branches).

Faults the system recovers from: `weak`, `jerky`, `pause`, `vibration`. A `speed` fault must end in a halt. All metrics are computed on the TRANSIT segment.

Every number in the thesis comes from a JSON file in `reports/`. A script in `scripts/` wrote each of those files from the episode logs in `data/`. `bash scripts/reproduce.sh` rescores everything from the logs and compares each output with the committed file.

## Layout

| Path | Contents |
|---|---|
| `webots/worlds/` | Scenes (`.wbt`) and PROTOs. `*_pw` is the main world: `dev_pw` is seeded (dev, block B), `eval_pw` is the fixed test world (block A). `*_abl`, `*_abl2` and `*_img` differ from `dev_pw` only in the camera controller. |
| `webots/controllers/` | `eval_ctrl_pw` (robot controller; `pw_core.py` holds the pure logic: gate, halt rules, rule correction, observation, reward), `camera_detect_c4` (Modules 1–3 online), `camera_detect_abl`, `camera_detect_abl2` (ablations), `camera_detect_img` (image capture), conveyor supervisors. `eval_ctrl_anomaly`, `conveyor_supervisor`, `conveyor_supervisor_c4` and `camera_detect_c4` are the unchanged reference controllers that F0 compares against. |
| `rssm/`, `sac/`, `utils/` | RSSM model and training pipeline, SAC agent, crop geometry. |
| `models/` | Frozen checkpoints of Modules 1–3 and the reference SAC (table below). |
| `results/train/sac_s{1,2,3}.pt` | The three SAC policies trained in the Webots loop (Module 4). |
| `scripts/` | Runners (`run_*.sh`), scorers (`score_*.py`), analysis scripts, offline tests, `reproduce.sh`. |
| `reports/` | Every scored JSON cited by the thesis, plus `reports/figures/`. |
| `data/` | Episode logs per phase (`results_<phase>.tar.zst`), frame-0 embeddings (`emb_frame0.tar.zst`), RSSM training joints and phases (`rssm_train_nominal.tar.zst`). |
| `training/` | Training and export of Modules 1–3: encoder ONNX export, ANFIS fit, RSSM training report, C4 crop study. |
| `sha256_*.txt` | Hash lists that the runners check before every phase. |
| `provenance/sha256_original/` | The same lists as they were when the experiments ran (see Changes from the original run). |
| `provenance/recording_host.json` | The machine that ran the Webots blocks and recorded the latency samples. |
| `provenance/prereg_chronology.md` | Commit, time and sha256 of the preregistration before each run it governs; origin of the inherited ANFIS and Layer 1 constants. |

## Naming

Every script and every result keeps the name the experiment had when it ran. The thesis does not use these names; the tables below translate them.

### Phases

| Name | Seed | What it is | Runner | Scorer | Output |
|---|---|---|---|---|---|
| `f0` | none, 11 | Reproduction check of the new controller against the reference controller | `run_pw.sh f0` | `score_f.py f0` | `reports/f0.json` |
| `f1` | 11 | Can `weak` be recovered in the `alpha * delta` form? | `run_pw.sh f1` | `score_f.py f1` | `reports/f1.json` |
| `f1b` | 11 | `jerky`/`pause` with a rule and an oracle correction (appendix A2) | `run_pw.sh f1b` | `score_f.py f1b` | `reports/f1b.json` |
| `f1c` | 12 | Rule `gq` on `jerky`/`pause` (A3) | `run_pw.sh f1c` | `score_f.py f1c` | `reports/f1c.json` |
| `f2` | 13 | Halt rule 0.90 x 8 and rule `gq90` (A4) | `run_pw.sh f2` | `score_f.py f2` | `reports/f2.json` |
| `train` | conveyor 301–303 | SAC training in the Webots loop, 3 seeds x 600 episodes | `run_pw.sh train` | `thesis_numbers.py` (N8), `train_nominal_gate*.py` | `results/train/sac_s*.pt` |
| `dev` | 61 | Development run, 7 branches x 6 faults, N = 20 (A6.4) | `run_pw.sh dev` | `score_f.py dev` | `reports/dev.json` |
| `test_b` | 71 | **Block B, main test.** 7 branches x 6 faults, N = 40 (A6.5) | `run_pw.sh test_b` | `score_f.py test_b` | `reports/test_b.json` |
| `test_a` | none | Block A: fixed test world, fixed fault levels, 5 branches (A6.6) | `run_pw.sh test_a` | `score_f.py test_a` | `reports/test_a.json` |
| `test_c` (C5) | 81 | Block B repeated on a new scene seed (A10) | `run_c5.sh test_c` | `score_c5.py` | `reports/test_c.json`, `paired_test_c.json`, `throughput_test_c.json`, `thesis_numbers_test_c.json` |
| `abl` | 71 | Ablation without Module 2 (`noM2`) and without Module 3 (`noM3`) (A8) | `run_abl.sh abl` | `score_abl.py` | `reports/abl.json` |
| `abl2` | 71 | Direct `alpha*` baseline (`astar`) and joint-error baseline (`jerr`), policy seed 2 (A9) | `run_abl2.sh abl2` | `score_abl2.py` | `reports/abl2.json` |
| `abl3` | 71 | `astar` with policy seeds 1 and 3 (A9.1) | `run_abl3.sh abl3` | `score_abl3.py` | `reports/abl3.json` |
| `img` (C1, C2) | 303, 61 | Image capture for the review checks C1 and C2 | `run_img.sh c1`, `run_img.sh c2` | `c1_scene.py`, `c2_norm.py` | `reports/c1_scene.json`, `reports/c2_norm.json` |

Other review checks, computed from logs only: `paired.py` (paired sensitivity analysis of block B), `review_checks.py` (after-halt scene distance, speed episodes not halted, nominal gate openings, wall clock), `throughput.py` (A7, throughput), `train_nominal_gate.py` and `train_nominal_gate_cause.py` (nominal gate openings during training and their cause), `anfis_rules.py` (rule table of the deployed ANFIS), `calib_abl.py`, `calib_abl2.py` (dev calibration of the ablation constants), `run_tables.py` (training tables of the appendix and the INVALID_SUPPLY audit of chapter 5).

### Branches (control modes)

| Name | Thesis name | Meaning |
|---|---|---|
| `c` | No intervention | No correction and no halt rule |
| `off` | Fail-safe halt | No correction, halt at 0.60 x 5 |
| `off90` | Fail-safe, raised threshold | No correction, halt at 0.90 x 8 |
| `gq90` | Rule-based correction | `delta = clip(q* - q, +-0.30)` behind the gate, halt at 0.90 x 8 |
| `on_s1`, `on_s2`, `on_s3` | SAC policy, seed 1/2/3 | Gated residual SAC `results/train/sac_s<k>.pt`, halt at 0.90 x 8 |
| `noM2_s<k>`, `noM3_s<k>` | Ablations | `on_s<k>` without the RSSM (nearest-embedding distance replaces KL) or without the ANFIS (KL threshold `tau`) |
| `astar_s<k>`, `jerr_s<k>` | Baselines | `on_s<k>` with ANFIS replaced by its target formula, or alpha from the joint error |
| `gm`, `gq`, `oracle`, `oracle6`, `oldsac`, `onn` | Pilot branches | Only in F1–F2 and in training (`onn`: SAC without a halt rule) |

### Protocol codes

The experiments followed a preregistration that was written before each run. Code comments cite its sections and appendices:

| Code | Content |
|---|---|
| sections 3–10 | System, seeds, parameter ranges, branches, pilots F0/F1, dev, test |
| A1 | Can spacing in the seeded supervisor, `done = 1` on the last transition |
| A2, A3, A4 | Pilots F1b, F1c, F2 and their decision rules |
| A5, A5.1 | Training decision; keep checkpoint s3 |
| A6 (A6.1–A6.8) | Halt rules, branches, faults, dev, block B criteria (A6.5), block A (A6.6) |
| A7 | Throughput, descriptive |
| A8, A8.1, A8.2 | Module 2 and Module 3 ablation and its calibration |
| A9, A9.1 | `astar` and `jerr` baselines |
| A10 | Block B repeated on scene seed 81 (C5) |

C1 and C2 are the review checks listed above. The thesis numbers `N1`–`N12` (`reports/thesis_numbers.json`, written by `scripts/thesis_numbers.py`) are summary numbers that combine several reports. The text of the thesis cites them by key.

## Models

| File | Module | sha256 (first 16) |
|---|---|---|
| `models/encoder/dinov2_small_fixed_cls140.onnx` | 1. DINOv2 ViT-S/14, 140 x 140 input, CLS output | `dcda429a298fec5d` |
| `models/rssm/rssm_c4.pt` | 2. RSSM (336,384 parameters; 50 epochs, lr 3e-4, free bits 0.5) | `a965e94ea8f1de09` |
| `models/anfis/dev/anfis_kx_k10_x0.124703.pt` | 3. ANFIS (2 inputs, 6 rules), target `clip(KL/10 + x3_std/0.124703, 0, 1)` | `95ef8314e2123134` |
| `results/train/sac_s{1,2,3}.pt` | 4. Residual SAC, three seeds | `sha256_policies.txt` |
| `models/anfis/anfis_detector.pt`, `anfis_transit_v2.pt`, `anfis_transit_v4.pt` | Loaded by `camera_detect_c4` for logging only; no reported number uses them | |
| `models/sac/sac_final.pt` | Reference SAC of the controller F0 compares against | |
| `models/anfis/anfis_v6ens_c4_mean.pt` | Source of `q_nom.npy` (nominal TRANSIT trajectory), via `scripts/make_qnom.py` | |

## Requirements

- Ubuntu 22.04, Python 3.10.12 and Webots R2025a. Webots starts controllers with the system interpreter, so install the packages for `/usr/bin/python3`: `/usr/bin/python3 -m pip install --user -r requirements.txt`.
- Scoring and analysis run on CPU and do not need Webots. `zstd` and GNU tar are needed to unpack `data/`.

## Reproducing the results

### 1. Rescore from the shipped logs (no Webots, about 5 minutes)

```bash
bash scripts/reproduce.sh            # PY=/usr/bin/python3 bash scripts/reproduce.sh to pick the interpreter
```

The script does the following:
- unpacks `data/` into `results/`;
- runs every scorer and analysis script listed in the phase table, except the three that need the raw data (see below);
- compares each output with the committed file, field by field;
- runs the offline tests: scorer selftests, `test_pw.py` (controller logic on a fake Webots) and the `abl_core` selftest.

At the end it prints the failures in three groups: software errors (a command exits with a code other than 0), failed selftests, and output mismatches. It exits with code 0 only when there is none, and with code 1 otherwise.

#### Scope

All 25 outputs match on the machine that recorded the logs: Ubuntu 22.04, x86-64, Python 3.10.12, with the pinned versions of `requirements.txt` installed for `/usr/bin/python3`.

An independent check on macOS gave the following results. They were obtained before the `cpu()` fix in `thesis_numbers.py`.
- 21 of the 25 outputs matched unchanged.
- 2 outputs differed in 4 `alpha_mean` values, by about 1e-8.
- 2 outputs were not written, because `thesis_numbers.py` read `/proc/cpuinfo`. It now falls back to `platform` when that file is absent.

25/25 has not been confirmed on another machine. On another platform, floating-point values can differ in the last digits.

The scorers rewrite files in `reports/`, and the script keeps a copy of the committed files in a temporary folder. Restore the committed files with `git checkout reports`.

#### Expected differences

`compare_json.py` reports these fields and does not count them as mismatches:
- `N1b/per_seed` and the `N11` actor times in `thesis_numbers.json`. They are wall-clock times of the SAC actor, measured again on every run. The committed values are the ones cited in the thesis.
- `N1b/reproduction_host` in `thesis_numbers.json`: the CPU, OS, torch build and thread count of the machine that timed the actor. `N1/recording_host` describes the machine that recorded the camera latency samples; it is read from `provenance/recording_host.json` and does not change between runs.
- `N12/note` in `thesis_numbers.json`. It records that the committed actor times are the thesis values.
- `placed`, `jd8_mean`, `timeouts` and `fuzzy_coverage` in `dev.json`. These four descriptive fields were added to the scorer after dev was scored. All other fields match.
- `checkpoint` in `anfis_rules.json`. It is the absolute path of the input file.

`score_f.py f1` exits with code 1 by design: the scorer returns 1 when a pilot fails, and F1 did not pass (the thesis reports this). `reproduce.sh` prints `EXPECTED FAIL` for this command and does not count it. It is the only exception.

The selftest case `no_pairs_and_zero_diffs` in `score_f.py selftest` checks a Wilcoxon p-value on synthetic pairs with one zero difference and nine negative differences. Its expected value is set for the pinned SciPy 1.15.3, which drops the zero and runs the exact test (p = 1/2^9). SciPy 1.10.1 and earlier used the normal approximation (p = 0.0038429), so the case fails under those versions. The real block B result does not depend on this case: `test_b.json` matches under both versions.

The scorers `score_abl2.py`, `score_abl3.py` and `score_c5.py` do not overwrite a dated Markdown report (`reports/<date>_<name>.md`). `reproduce.sh` moves such reports from an earlier run into its temporary folder, so it can run twice on the same day.

#### Paths

The logs keep the absolute paths of the machine where the runs were made. The camera controller prints the model files it loads, the robot controller prints `[Cam45-PW] policy ok <checkpoint>`, and `manifest.tsv` names the cell folder. The logs are shipped unchanged, so they match the raw data byte for byte.

One scorer check reads these paths: every `policy ok` line must name `results/train/sac_s<k>.pt`. The check accepts that file under the repository root (`P`) or under the recording folder `RECORDED_ROOT`. Both are defined at the top of `scripts/score_f.py`, and the other scorers import them from there. Override `RECORDED_ROOT` with the environment variable `PW_RECORDED_ROOT`. A new Webots run from this repository records paths under `P`, so it needs no setting.

#### Scripts that need the raw data

The raw results (9.3 GB with embeddings and images) are in the public Hugging Face dataset [haitran-13/hcmut-thesis-artifact](https://huggingface.co/datasets/haitran-13/hcmut-thesis-artifact). Check the files with `sha256sum -c SHA256SUMS.txt`. Each `results_<phase>.tar` unpacks to `results/<phase>/`, so unpack it with `tar -xf <file>` from the root of this repository.

| Data | Hugging Face file |
|---|---|
| one phase (`f0`–`f2`, `train`, `dev`, `test_a`, `test_b`, `test_c`, `abl`, `abl2`, `abl3`, `img`) | `results_<phase>.tar` |
| RSSM training set (198 nominal episodes) | `rssm_c4_train.tar` |
| Crop study runs (embeddings, joints, phases, snapshots) | `crop_study_20261026.tar` |

Three scripts need these data:
- `calib_abl.py` and `calib_abl2.py` need the full embeddings of `results/dev/c`.
- `c2_norm.py` needs `results/img/c2_c_jerky` with its encoder crops.

They were checked against the raw data on the recording machine:
- `calib_abl2.py` reproduced `abl2_calib.json` exactly, and `calib_abl.py` reproduced `abl_bank.npy` byte for byte.
- `abl_calib.json` and `c2_norm.json` reproduce to float32 precision. The constants `tau`, `a` and `b` differ by less than 3e-7 (relative), and `c2_norm.json` by at most 7e-7 (relative). Every count, flag and decision is equal.
- The ablation runs used the committed `abl_calib.json`. Each run log records its hash prefix (`calib_sha`).

### 2. Run the experiments again in Webots

Each runner checks the hash lists before it starts, and runs one Webots at a time. `DRY=1` prints the cells without starting anything.

```bash
DRY=1 bash scripts/run_pw.sh test_b
bash scripts/run_pw.sh test_b          # 42 cells x 41 episodes
python3 scripts/score_f.py test_b
```

Runners write to `results/<phase>/`. Unpack `data/` only when you want to rescore; a new run needs an empty `results/<phase>/`. The phases depend on each other: `dev`, `test_*`, `abl*` read `results/train/sac_s*.pt`, `abl*` read `reports/abl_calib.json`/`abl2_calib.json` and `reports/abl_bank.npy`, and their scorers compare against `results/test_b`.

### 3. Retrain the modules

- **Module 1 (encoder).** The source graph is `onnx/model.onnx` of the public Hugging Face model `onnx-community/dinov2-small` (revision `8b1f705a3a7f6f062f6bdd21986c1583d3ef105d`, sha256 `f22797eabf810a75e41de68d378541ebea372122b25c4ce3ef25ff618250c20a`). That graph is the ONNX export of `facebook/dinov2-small` (Apache-2.0). The export script fixes the input size and appends the CLS head; running it reproduces the shipped encoder byte for byte:
  ```bash
  hf download onnx-community/dinov2-small onnx/model.onnx --revision 8b1f705a3a7f6f062f6bdd21986c1583d3ef105d --local-dir src
  python3 training/encoder/export_dinov2_onnx.py --source src/onnx/model.onnx --output dinov2_small_fixed_cls140.onnx --resolution 140
  ```
- **Crop C4.** `training/crop_study/` holds the crop study (`crop_study.py`, its JSON and its figures). This study chose the box `109,80,549,520`. It read the full 640 x 640 camera frames of 3 episodes for each of 7 scenarios (7.2 GB). Those frames were deleted after the figures were made, so the study can be read but not rerun from data. The per-run embeddings, joints, phases and snapshots remain, in `crop_study_20261026.tar` of the Hugging Face dataset.
- **Module 2 (RSSM).** Unpack `data/rssm_train_nominal.tar.zst` (joints and phases of 198 nominal episodes; `manifest.tsv` names the source run). Take the embeddings from `rssm_c4_train.tar` of the Hugging Face dataset, then run:
  `python3 rssm/phase2_2_pipeline.py --phase-train <phase_train> --epochs 50 --lr 3e-4 --kl-beta-max 1.0 --free-bits 0.5 --seed 42 --checkpoint <out>.pt --report <out>.json`.
  The original training report is `training/rssm/rssm_c4_report.json`.
  A rerun on the recording machine (CPU, about 105 minutes) gave the same losses to four decimals for epochs 1–20 and the same final losses (epoch 50: reconstruction 0.0903, KL 0.5011 against 0.5010). It does not give the same weights: floating-point differences grow after epoch 20, and one tensor differs by up to 13 % (relative norm). On 10 episodes of each condition of block B (no-intervention branch), the per-step TRANSIT KL of the rerun model has a Pearson correlation of 0.915 with the shipped model on nominal episodes and at least 0.997 on the five faults, with medians within about 2 %. The results in the thesis use the shipped checkpoint.
- **Module 3 (ANFIS).** `python3 training/anfis/retrain_anfis_kx_c4.py --K 10 --X 0.124703 --out <out>.pt`. The ANFIS is fit on synthetic samples of its target formula, so it needs no data. A rerun gives the shipped weights exactly.
- **Module 4 (SAC).** `bash scripts/run_pw.sh train`.

## Changes from the original run

This repository is a copy of the experiment folder. The changes are listed here.

- Comments and docstrings: references to internal notes were replaced with "the preregistration" or "review check", and the Vietnamese words were translated. Code logic is unchanged.
- Scorer output strings:
  - `A_NO_GATE` in `score_f.py` was translated to English. The same string was replaced in the committed `reports/test_a.json`.
  - The `plan` field written by `thesis_numbers.py` no longer names an internal file. It was changed the same way in `reports/thesis_numbers.json`.
- Paths:
  - `make_qnom.py` reads its checkpoint from `models/`.
  - `test_pw.py` imports `scripts/v8_rules.py` (copied here, used only for the jerk metric test).
  - The training scripts use this repository's layout.
- Checks:
  - The policy-path check in `score_f.py`, `score_abl.py`, `score_abl2.py` and `score_abl3.py` also accepts the folder where the runs were recorded (`RECORDED_ROOT`).
  - `train_nominal_gate_cause.e0` reads `ep*_emb0.npy` (the frame-0 row) when the full `ep*_emb.npy` is absent.
- `score_f.py`: the expected p-value of the selftest case `no_pairs_and_zero_diffs` was updated for SciPy 1.15.3 (see Expected differences).
- `thesis_numbers.py`: `cpu()` no longer requires `/proc/cpuinfo`; `N1` records `recording_host` from `provenance/recording_host.json`; `N1b` records the timing machine as `reproduction_host`. Only these fields changed in `reports/thesis_numbers.json` and `reports/thesis_numbers_test_c.json`.
- New files: `scripts/reproduce.sh`, `scripts/compare_json.py`, and `scripts/run_tables.py`. The last one recomputes from the logs the training tables and supply audit that were only in the per-run Markdown reports; its selftest checks every count against the thesis tables.
- `sha256_*.txt` were recomputed for the edited files. Models, worlds and policies are unchanged; their hashes are the same as in `provenance/sha256_original/`.
- Not included:
  - smoke runs and the unscored first attempt of F0/F1;
  - per-run Markdown reports;
  - embeddings and images (in the Hugging Face dataset);
  - the preregistration document itself, which is internal and written in Vietnamese. Its content is summarised in the protocol codes above, and `provenance/prereg_chronology.md` gives its commit history and hashes;
  - the earlier development stage that fixed the ANFIS target constants (`K = 10`, `X = 0.124703`) and the C4 crop on dev seeds 14 and 15. That stage belongs to a separate repository; this artifact ships its outcome, the checkpoint `models/anfis/dev/anfis_kx_k10_x0.124703.pt`, which a rerun of `training/anfis/` reproduces exactly.
