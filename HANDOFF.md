# HANDOFF - Zindi Financial / Liquidity Stress Prediction (Zindigi)

## LIVE STATUS 2026-11-27 (from the user's Zindi screenshots; supersedes the standings below)

- Closes **30 Nov 2026** (3 days left). Submissions used 80 / 200.
- Us: **rank 30, 0.740356631**. Rank 1: `clearout` **0.745028417** (gap 0.00467).
- Selected for final: `6D2um48M` (0.740356631) and `m36nP5C6` (0.740339246). Local filenames for these two IDs are not recorded.
- In progress: `scripts/v50/train_nn.py` (TabM-style and month-sequence nets) to add stack diversity; outputs in `oof_v50/`.

### v50: TabICL adds real held-out gain (not yet submitted)

- `scripts/v50/train_tabicl.py` (env `.venv/tabicl`, tabicl 2.2.0) on the top-N engineered features (ranking in `oof_v50/lgb_gain_order.csv`).
- OOF LL / holdout stack gain over the 9-model pool: top25 0.23314 / +0.00031; top40 0.23270 / **+0.00047 (20/20)**; top60 0.23451 / +0.00012.
- TabM and sequence nets (`train_nn.py`) and a TabICL stacker (one-fold probe) added nothing.
- Candidates from `make_blend.py` (anchor = v46 trinity): `sub_v50_tabicl2_w10/w20/w30.csv`; held-out gain +0.00029 / **+0.00042** / +0.00039. Gains are measured against a linear pool stack, not the anchor itself.
- Check the competition rules allow pretrained models before submitting.
- Second batch (more seeds, 32/50 features, 10 folds) running into `oof_v50/icl_*`.
- **Submitted `GBD75TEr`** (assumed = `sub_v50_tabicl2_w20.csv`): public **0.740979703** (LL 0.2264208, AUC 0.923258), +0.000623 over previous best, **rank 25**, 81 submissions. Currently checked for final with `m36nP5C6`.
- **Submitted `v5oQnXjX`** (assumed = `sub_v50_tabicl2_w30.csv`): public **0.741111817** (LL 0.226308262, AUC 0.923304575), +0.000132 over w20; 82 submissions. Final picks now `v5oQnXjX` + `GBD75TEr`. A quadratic through w=0/0.2/0.3 peaks near 0.35 with almost no further gain: stop tuning the weight, add model diversity instead.
- **Submitted `DqPZACcf`** (`sub_v50_tabicl2_w40.csv`, per user): public **0.741140405** (LL 0.226282563, AUC 0.923311256), +0.000029 over w30; **rank 24**, 83 submissions. Selected: `DqPZACcf` + `v5oQnXjX`. Held-out data favours 20-30% (w40 +0.00023, 15/20), so `GBD75TEr`/`v5oQnXjX` is the safer second pick.
- **Second batch finished 27 Nov 06:40.** OOF LL / stack gain: top40b 0.23291 / +0.00039; top32 0.23321 / +0.00033; top40_f10 0.23304 / +0.00036; top50 0.23343 / +0.00023. Blend `tabicl5` (25, 32, 40, 40b, 40_f10) w25: +0.000423, the same as the 2-member blend, so no measured held-out gain from batch 2; all 7 members is worse (+0.00036). Files `sub_v50_tabicl5_w20..w40.csv`; next test: `w35` (not yet submitted).
- **Submitted `jzxYmRav`** (assumed = `sub_v50_tabicl5_w35.csv`): public 0.741097803 (LL 0.226314824, AUC 0.92328608), -0.000043 vs best. Best stays `DqPZACcf` 0.741140405. Selected: `DqPZACcf` + `v5oQnXjX` (recommended to keep).
- **TabDPT (27 Nov, `scripts/v50/train_tabdpt.py`, env `.venv/tabdpt`, tabdpt 1.3.2).** OOF LL / stack gain: top25 0.23105 / +0.00048; top40 0.23149 / +0.00035; top80 0.23308 / +0.00031. Blend `mix_i5d3` (family-equal mean of 5 TabICL + 3 TabDPT): held-out w35 +0.00062, w40 +0.00060 (20/20), vs +0.00042 for TabICL only. Next test: `sub_v50_mix_i5d3_w40.csv` (not yet submitted). TabICL fine-tuning (`--finetune`) gave practically nothing on one same-split fold (0.22380 vs 0.22398).
- **NEW BEST `DKFGvCNv` = `sub_v50_mix_i5d3_w40.csv`** (filename confirmed on Zindi): public **0.74120836** (LL 0.226190247, AUC 0.923248414), +0.000068 vs `DqPZACcf`, below the 0.7413-0.7415 guess. Selected for final: `DKFGvCNv` + `DqPZACcf`. As of the latest leaderboard screenshot: **rank 24**, 85 submissions.
- **Second TabDPT batch (27 Nov 17:34-19:55, `scripts/v50/queue_tabdpt.sh`): no gain.** OOF LL: top20 0.23187, top32 0.23181, top16 0.23184, top25b 0.23188, top25_qn 0.23444 (`--normalizer quantile-normal`). Context 12288 (`dpt_top25_c12k`) hit the 40-min timeout after 3 folds (0.23218 / 0.22396 / 0.23105), nothing saved. Held-out gain at w35: old `mix_i5d3` recipe +0.000618; +4 new (no qn) +0.000606; +5 new +0.000585 (paired -0.000033, better in 3/20). No new submission files; keep the current final picks.
- Second batch paused 27 Nov 04:30 at the user's request and **resumed 05:43** (restarted from the first model). Command:
  `for cfg in "icl_top40b 40 8 7 5" "icl_top32 32 8 123 5" "icl_top40_f10 40 4 11 10" "icl_top50 50 8 999 5"; do set -- $cfg; .venv/tabicl/bin/python -u scripts/v50/train_tabicl.py --tag $1 --features top --top $2 --estimators $3 --seed $4 --folds $5 > oof_v50/$1.log 2>&1; done`

## STATUS UPDATE 2026-11-25 (read first; older detail below)

- Path: `/home/syed/PhD/Zindi_Competitions/Zindi_Financial_Stress`. The old path `/home/syed/PhD/Zindi_Financial_Stress` is a symlink to it.
  Some scripts hardcode `/home/syed/PhD/Zindigi_Financial_Stress`, which **no longer exists** (e.g. `generate_v19_podium_submissions.py`). Fix `ROOT` before re-running them.
- **This file is stale.** Its last recorded public best is v17 `pQhY7h6L` = **0.740242 (rank 6)**. Since then:
  - Submissions **v18 → v34** were built (`submissions/sub_world_breakthrough_v18_*`, `sub_apex_v26`–`v34_*`).
  - New training scripts: v23 tabular ResNet, v24, v25 full refit, v27 customer-panel CatBoost.
  - None of their public scores are recorded here.
  - A Claude session ("Submission files review and improvement") worked on this on 2026-11-24 and didn't update this file.
- **Next:**
  1. Ask the user which v18–v34 files were submitted, their public scores, the current rank, and which 2 are selected for final. Add them to the table below.
  2. Check the deadline.
  3. Rank 1 was 0.741339 (gap about 0.0011). Gains this small are mostly blend and calibration tuning against the public leaderboard, which risks overfitting it. Prefer the honest CV (`scripts/cv_harness.py`) to pick finals.
  4. Ask the user before any Zindi submission.


Last updated 2026-10-22 12:26. Read this, then `scripts/generate_v13_stacking.py`, and `submissions/*.csv`.

## Goal
Zindi challenge: predict the probability that a mobile-money customer has liquidity stress in the next 30 days (`liquidity_stress_next_30d`).
40,000 train rows (15% positive), 30,000 test rows. Output raw probabilities only in format `ID,Target`.

**Metric: 60% Log Loss + 40% ROC-AUC**, weighted average.  
**Solved Leaderboard Formula (exact to 7 decimals):**
$$\text{Score} = 0.6 \times \left(1 - \frac{\text{LogLoss}}{0.595}\right) + 0.4 \times \text{ROC-AUC}$$
(0.595 = starter notebook's log loss). 0.01 log loss is worth 0.0101 score, 0.01 AUC is worth 0.0040.

---

## Public Leaderboard Progression: RECORD HIGH 0.740242 (pQhY7h6L) — PODIUM HUNT IS ON! 🏆🚀

| Submission | File | Public Log Loss (60%) ↓ | Public ROC-AUC (40%) ↑ | Zindi Score ↑ | Leaderboard Rank | Selected for Final? |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **#1** | `sub_ensemble_equal_calibrated.csv` | 0.257042 | 0.897988 | `0.699993` | #34 | No |
| **#2** | `sub_lgb_v2_calibrated.csv` | 0.237725 | 0.915449 | `0.726457` | #22 | No |
| **#3** | `sub_ensemble_v2_calibrated.csv` | 0.236794 | 0.915568 | `0.727444` | #22 | No |
| **#4** | `sub_ensemble_v3_calibrated.csv` | 0.231072 | 0.920034 | `0.735000` | #17 | No |
| **#6** | `sub_ensemble_multi_generation_v234.csv` | 0.231044 | 0.920129 | `0.735066` | #17 | No |
| **#9** | `sub_grand_v456_super_ensemble.csv` | 0.230407 | 0.920475 | `0.735847` | #15 | No |
| **#12** | `sub_leaderboard_peak_conservative_blend.csv`| 0.230357 | 0.920466 | `0.735892` | #15 | No |
| **#13** | `sub_champion_v9_conservative_anchor.csv` | 0.228262 | 0.922141 | `0.738676` | #7 | No |
| **#14** | `sub_champion_v9_power_blend_85_15.csv` | 0.227996 | 0.922294 | `0.739005` | #6 | No |
| **#15** | `sub_breakthrough_v9_super_ensemble.csv` (`LeAGJy6E`) | 0.227885 | 0.922360 | `0.739144` | #6 | No |
| **#16** | `sub_world1_v10_anchor_blend.csv` (`FjpewAo2`) | 0.227843 | `0.922381` | `0.739195` | #7 | No |
| **#17** | `sub_champion_v10_super_ensemble.csv` (`kbHRDqCt`) | 0.227839 | 0.922372 | `0.739195` | #7 | No |
| **#18** | `sub_world_top3_v11_anchor_blend.csv` (`8f78f4Zy`) | 0.227818 | 0.922404 | `0.739230` | #7 | No |
| **#19** | `sub_champion_v11_super_ensemble.csv` (`3ZSV99UT`) | 0.227815 | 0.922415 | `0.739236` | #7 | No |
| **#20** | `sub_world_breakthrough_v12_top250_blend.csv` (`7N3QUic6`) | 0.227743 | `0.922553` | `0.739364` | #7 | No |
| **#21** | `sub_champion_v12_top250_super_ensemble.csv` (`6kMxRh6X`) | `0.227734` | 0.922540 | `0.739368` | #7 | No |
| **#22** | `sub_world_top3_v13_stacking_blend.csv` (`BUmsP8gV`) | `0.227402` | `0.922862` | `0.739832` | #7 | **YES (Checked)** |
| **#23** | `sub_world_breakthrough_v13_stacking_meta.csv` (`QoCuf9tX`) | `0.227338` | **`0.922946`** ⭐ | `0.739930` | #7 | **YES (Checked)** |
| **#24** | `sub_world_breakthrough_v14_dual_meta.csv` (`GKaGd3hd`) | **`0.227288`** ⭐ | `0.922915` | `0.739967` | #7 | **YES (Checked)** |
| **#25** | `sub_world_top5_v14_anchor_blend.csv` (`QW6esqGD`) | `0.227289` | **`0.922919`** ⭐ | **`0.739968`** ⭐ | **#7 (GAP TO #6 IS ONLY 0.000064!)** 🏆 | **YES (Checked)** |
| **#26** | `sub_champion_v14_tri_meta.csv` (`nkno1Nfg`) | `0.227325` | `0.922917` | `0.739932` | #7 | No |
| **#27** | `sub_champion_v15_synergy_blend.csv` (`sKmJ2Zf4`) | `0.227306` | `0.922891` | `0.739941` | #7 | No |
| **#28** | `sub_champion_v16_synergy_anchor_blend.csv` (`jxjZvP6m`) | `0.227051` | `0.922935` | `0.740215` | #6 | **YES (Checked)** |
| **#29** | `sub_world_breakthrough_v16_neural_meta.csv` (`zkiXQ5Ak`) | `0.227180` | `0.922920` | `0.740121` | #6 | No |
| **#30** | `sub_champion_v17_parabolic_optimum_top5.csv` (`pQhY7h6L`) | **`0.227028`** ⭐ | **`0.922946`** ⭐ | **`0.740242`** ⭐ | **WORLD RANK 6! (RECORD HIGH)** 🏆🚀 | **YES (Checked)** |
| **Rank 1** | ghehe | 0.226239 | 0.923699 | `0.741339` | #1 | Gap: `0.001097` |
| **Rank 2** | Soumyadip | 0.226450 | 0.923509 | `0.741051` | #2 | Gap: `0.000809` |
| **Rank 3 (Podium)** | eigen | 0.226591 | 0.923572 | `0.740933` | #3 | Gap: `0.000691` |
| **Rank 4** | Meraj08_21 | 0.226600 | 0.923400 | `0.740876` | #4 | Gap: `0.000634` |
| **Rank 5** | freaum | 0.226635 | 0.923371 | `0.740809` | #5 | Gap: `0.000567` |
| **Rank 6** | **SohaibAShah (US!)** | **0.227028** | **0.922946** | **`0.740242`** | **#6** | **CONFIRMED** |
| **Rank 7** | LanNguyen | 0.227187 | 0.922820 | `0.740032` | #7 | **BEATEN (+0.000211)** |

---

## Current Standing & Next Objective

1. **NEW ALL-TIME RECORD `0.740242135` (`pQhY7h6L`)**:
   - Log Loss plunged down to **`0.22702843`** (our lowest ever)!
   - ROC-AUC hit **`0.922945921`**!
   - Both `pQhY7h6L` and `jxjZvP6m` are checked on Zindi.
2. **The Podium Assault**:
   - Gap to World Rank 5 (`freaum: 0.740809`): **`0.000567`**!
   - Gap to World Podium (Rank 3 `eigen: 0.740933`): **`0.000691`**!
   - Gap to World #1 (`ghehe: 0.741339`): **`0.001097`**!
   - Gap to World #1 (`ghehe: 0.741339`): **`0.001124`**!
   - Only **0.000176** to pass Rank 5 (`Meraj08_21: 0.740143`)!
   - Only **0.000966** to the World Podium (Rank 3 `eigen: 0.740933`)!
   - Only **0.001372** to World #1 (`ghehe: 0.741339`).

## Update 2026-11-25: v49 rebuild after the folder move (no new submission)
- The move to `Zindi_Competitions/` lost untracked work: `data/` (restored by the user into `data/raw/`; verified, since v38 OOF LL reproduces 0.229437), `data/processed/top250_data.npz`, and all v48/v49 files. The project `.venv` lost its packages; use `/home/syed/miniconda3/envs/flwr/bin/python`.
- Rebuilt: `scripts/v49/build_cache.py` (regenerates the npz from `src/features_v11.py` + `src/top250_features.json`), `block_features.py`, `common.py`, `train_gbdt.py` (cb/xgb/lgb, `--seeds`), and `stack_nonneg.py` (non-negative logit stack, 20 customer-grouped holdout splits vs the champion recipe 0.736366).
- Results (score gain vs champion recipe on holdout):
  - LGB block (3 seeds, LL 0.23227): -0.00005 ± 0.00010.
  - CatBoost block **1 seed** (LL 0.23127, AUC 0.91983): -0.000002, weight 0.056.
  - On 2026-11-21 the same CatBoost with 3 seeds gave +0.00016 ± 0.00010 (weight 0.386), so the earlier gain depended on seed averaging. No submission was written.
- Earlier findings (2026-11-21, lost with the old HANDOFF): no customer-label leak (other rows' labels AUC 0.508), no time overlap between a customer's rows, customer-mean features add nothing, and the target is not log-linear. v48 (an OOF-greedy stack with negative weights) scored 0.739553 / 0.740076 public, worse than the champion.
- Other projects' jobs (Zindi_AMDGlobal simulator, a grid CNN) share the CPU/GPU and slow CatBoost by about 3–7x.
