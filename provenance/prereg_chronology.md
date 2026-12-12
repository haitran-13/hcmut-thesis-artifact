# Preregistration chronology

The preregistration is an internal document written in Vietnamese. It is not published here. It is kept in the private experiment repository as `research_notes/proposal_weak_registration.md`. Each protocol change was added as an appendix and committed before the runs it governs. This registration is the last of several iterations kept in the private repository; the earlier iterations were exploratory runs.

The table gives, for each appendix:
- the commit that added it;
- the last commit of the document before the first run it governs, with the sha256 of the document at that commit;
- the start of that first run.

All times are UTC+7. The start of a run is the modification time of the earliest file under `results/<phase>/` or `results/<phase>_smoke/`; the earliest file is always a `run_config.txt`, which the runner writes when a cell starts. A smoke run counts as the first run.

| Appendix | Governs | Added in | Last commit before the first run | sha256 of the document at that commit | First run starts |
|---|---|---|---|---|---|
| Base (sections 1–12) | F0, F1, first attempt | `bf1f984` 2026-11-23 19:49:08 | `bf1f984` 2026-11-23 19:49:08 | `baab49553c6725a036228f215c5f067f959ba2f97d5c3b86db1d08d7fdce7e19` | 2026-11-23 20:20:42 (`attempt1`) |
| A1 | F0, F1 rerun | `96bd71f` 2026-11-23 20:39:01 | `96bd71f` 2026-11-23 20:39:01 | `f77b16db881141bd2c8f997529f41ce5b5f5429b7b3cdadb805329a08fc0776b` | 2026-11-23 20:45:53 (`f0`) |
| A2 | F1b | `7fa0c24` 2026-11-24 05:01:44 | `7fa0c24` 2026-11-24 05:01:44 | `122da2e4840f8910cc65b77320bf329e75fa88bc324574fcf9aae181a41fc9dc` | 2026-11-24 05:09:53 |
| A3 | F1c | `6ac68df` 2026-11-24 06:06:52 | `6ac68df` 2026-11-24 06:06:52 | `d424e806c340af77efac0797793044c3b45e2f478e64f6d12bf3bd837449762a` | 2026-11-24 06:13:49 |
| A4 | F2 | `128109c` 2026-11-24 07:38:29 | `128109c` 2026-11-24 07:38:29 | `c8ee63d88c2a3eada0a2a906812a5d39ef05422f563037900c5c362dd37c778e` | 2026-11-24 07:44:01 |
| A5 | SAC training | `6e8e7be` 2026-11-24 16:06:50 | `6e8e7be` 2026-11-24 16:06:50 | `2c7580e530a4a0735711462e28ed3a98b2d55a9e16f3563749f589eda2ef350f` | 2026-11-24 16:11:50 (`train`) |
| A5.1 | dev, blocks B and A | `7826bc0` 2026-11-25 05:25:22 | `f673a41` 2026-11-25 05:36:52 | `3086e324b8bc05581b7104fc472a7e1785b5c317bd34e30cf051cf151d3fee9c` | 2026-11-25 12:40:19 (`dev`) |
| A6 (A6.1–A6.7) | dev, blocks B and A | `f673a41` 2026-11-25 05:36:52 | `f673a41` 2026-11-25 05:36:52 | `3086e324b8bc05581b7104fc472a7e1785b5c317bd34e30cf051cf151d3fee9c` | 2026-11-25 12:40:19 (`dev`) |
| A6.8 | block B (`test_b`), block A | `f245369` 2026-11-25 19:02:39 | `1972f84` 2026-11-25 19:12:14 | `0be8545f817055cd08d3dea0cbd422de829da0ec5f1861146c6975b53a6fbc82` | 2026-11-25 19:20:01 (`test_b`) |
| A7 | throughput analysis; block A (`test_a`) | `406e810` 2026-11-26 05:58:45 | `406e810` 2026-11-26 05:58:45 | `63d854dbcd23023ace75e57890bd17424151993c6d828217eef8549f0cfa8ff6` | 2026-11-26 12:24:37 (`test_a`) |
| A8, A8.1, A8.2 | ablation without Module 2 / Module 3 (`abl`) | `ef2cf6b` 2026-12-02 05:06:55 | `d39024f` 2026-12-02 05:32:38 | `6e50445472ec842d9b7060883363f849cb92e57b8f2170e366bf2700d6fd4046` | 2026-12-02 16:11:54 (`abl_smoke`) |
| A9 | direct alpha* and joint-error baselines (`abl2`) | `97a85f2` 2026-12-06 11:00:28 | `7bd6aaf` 2026-12-06 11:41:39 | `3432601a93aa545ffa1675364efba4c8324d767974d3fdd4e2dd9bc84369cf82` | 2026-12-06 11:47:39 (`abl2_smoke`) |
| A10 | block B repeated on scene seed 81 (`test_c`) | `58c5d00` 2026-12-06 15:40:00 | `58c5d00` 2026-12-06 15:40:00 | `461f53a23df65272af3b52643375684ed317e45e5904a57f62e7e0b6eb914dc6` | 2026-12-06 19:45:39 (`test_c`) |
| A9.1 | alpha* with policy seeds 1 and 3 (`abl3`) | `7631a17` 2026-12-08 07:14:08 | `913b4c6` 2026-12-08 07:28:23 | `ce9a6f72b62d940ba5dd0e426367077368701e351b21a30f21e59ddc9d841f83` | 2026-12-08 07:31:13 (`abl3_smoke`) |

Notes:
- A7 was registered after block B had run. The throughput analysis of block B is therefore post-hoc and descriptive, as the thesis labels it. The analysis of block A was registered before block A ran.
- A8, A9, A9.1 and A10 are descriptive analyses.
- The paired analysis (`scripts/paired.py`, `reports/paired.json`, `reports/paired_test_c.json`) is post-hoc. It is not in the preregistration.

## Origin of the inherited constants

The ANFIS target constants `K = 10`, `X = 0.124703` and the Layer 1 floor 30/45 were not chosen in this study. They come from the earlier C4 rerun (a separate private repository), and the base registration inherits them unchanged (section 2).
- The values were chosen on dev seed 14 (round 1, commit `8fcdf29`, 2026-11-12 13:45:36) and dev seed 15 (round 2, commit `eced64e`, 2026-11-12 15:50:40). The round 2 scores are in `results/score_c4/dev_round2/score.json`.
- They were fixed as configuration `k10_x0.124703_l30-45` in appendix C1 of that repository's preregistration (`notes_c4/PREREG_c4.md`, commit `eae0ee8`, 2026-11-12 15:54:43). The resulting checkpoint is `models/anfis/dev/anfis_kx_k10_x0.124703.pt`, sha256 `95ef8314e212313479af383c550f548f510aa40ff85ccda538be728bc557858e`.
