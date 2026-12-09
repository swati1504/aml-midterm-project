# Final Project Part 1: notes for the write-up (HINT vs Midterm)

Everything here comes from the notebooks in `final/`. Raw numbers are in `final/outputs/p1*.csv`, and figures are in `final/figures/`.

| Notebook | What it does | Runtime |
|---|---|---|
| `part1_step0_reproduce_midterm.ipynb` | Re-runs the Midterm Part 2 final model (fit on train) to get validation predictions. Feature and model code is copied verbatim from `midterm/part2.ipynb`. | ~3 min CPU |
| `HINT_Final_Project_filled.ipynb` | Course HINT notebook with the data-conversion TODO filled in. Run in Colab. | few min CPU |
| `part1_analysis.ipynb` | Q3 stopping-reason errors, Q4 metrics beyond log loss, Q2 HINT vs midterm on test | <1 min |

Data: put the Final Part 1 Kaggle CSVs in `data/` at the repo root (git-ignored).

**"Midterm model" = the Midterm Part 2 final model** (the one submitted to Kaggle): a stacked LR over 5 base models with a per-phase start-year trend.
The original per-phase TF-IDF LR is shown only as a reference row.

## Checklist: what the spec asks in Part 1, and where it is below
| Spec | Where |
|---|---|
| Q1 HINT architecture + input features; how it differs from the midterm model | Q1 |
| Q2 Run pretrained HINT (Phase I/II/III, no retraining) on test; submit to Part 1 Kaggle; compare log loss with the Midterm Part 2 Kaggle score; discuss | Q2 (**HINT score still to fill in**) |
| Q3 For each reason: n and fraction predicted successful at 0.5; multi-label noted; discuss differences | Q3 table + insights |
| Q4 Alternative metric beyond log loss, applied to the midterm model on val; explain choice and what it reveals | Q4 |

## Reproduction check
- Midterm notes: val log loss 0.569, ROC-AUC 0.760, F1 0.737.
- Rerun: **0.568**, ROC-AUC 0.761, F1 0.733. Stacker weights are identical (lr_phase 0.25, lr_pool 0.30, hgb 0.41, kNN 0.10, MNB 0.00).
- The tiny differences come from library versions (KMeans/HGB). The original LR reproduces exactly (0.589).

---

## Q1. HINT vs the midterm model

**HINT** (Fu et al. 2022, *Patterns*): a deep model that turns three raw inputs into learned embeddings, then combines them through a small graph of "interaction" nodes.
- **Inputs:** drug molecules (SMILES), disease ICD-10 codes, and the eligibility-criteria text.
- **Encoders:**
  - Molecules: a message-passing neural network (MPNN) over the molecular graph, averaged over the trial's drugs.
  - Diseases: a GRAM-style encoder that uses the ICD-10 hierarchy, with attention over each code's ancestors.
  - Criteria: BioBERT sentence embeddings. Inclusion and exclusion criteria are embedded separately and combined.
- **Pretrained knowledge modules:**
  - Five ADMET predictors (absorption, distribution, metabolism, excretion, toxicity), pretrained on drug-property data and fed into a "pharmacokinetics" node.
  - A disease-risk module that learns from historical trial outcomes for each disease.
- **Hierarchical interaction graph:** 13 nodes (molecule, disease, criteria, interaction, disease risk, augmented interaction, A/D/M/E/T, PK, final).
  Each node is a fully connected + highway layer over its parents. A per-trial GCN with learned edge attention then refines the node embeddings, and the "final" node gives the success logit.
- **One model per phase**, trained on HINT's own benchmark (the TOP data, ClinicalTrials.gov). We use the released 2022 checkpoints without retraining.

**How it differs from our midterm model**
| | HINT | Midterm final model |
|---|---|---|
| Representation | Learned embeddings (MPNN, BioBERT, ICD hierarchy) | Hand-built and sparse: TF-IDF of criteria/disease/drug/ICD text, 26 eligibility-design features, RDKit descriptors, drug actions/pathways |
| Drug/disease track record | Implicit: disease-risk module + ADMET pretraining | Explicit: out-of-fold shrunk success-rate encodings per drug, disease, ICD-3 code and target (`hist`), plus Tanimoto nearest-neighbour outcomes |
| Phases | Three separate models | Pooled models with phase one-hot/intercepts (borrows strength from the larger Phase II set) |
| Time | No start-year input | Per-phase logistic start-year trend in the stacker (year capped at 2013 for test) |
| Model class | One deep network per phase | Stack of 5 classical models (per-phase LR, pooled LR, gradient boosting, kNN, MNB) combined by a logistic meta-learner that also Platt-calibrates |
| Training data | HINT benchmark split, not our training set | Our `outcome_train.csv` (8,037 rows) |
| Data needs | Needs SMILES for every drug and BioBERT embeddings | Works when there is no matched drug (54% of rows), with a missingness flag |

Point for the report: our midterm already borrowed HINT's central idea (a drug's and disease's historical outcomes).
In the midterm ablation, that `hist` block was the single most useful feature (removing it costs 0.033 CV AUC).

---

## Q2. Pretrained HINT on the test set

| Model | Test log loss (Kaggle, public LB) |
|---|---|
| Pretrained HINT (Phase I/II/III checkpoints, no retraining) | **0.61076** |
| Midterm Part 2 final model (stack + year trend) | **0.59274** |
| Midterm stack without year trend (diagnostic) | 0.59799 |

- HINT is **0.018 log loss worse** than our midterm model, and worse even than the midterm stack without its year trend.
- **Caveat:** each public leaderboard scores about 50% of the test set. Both competitions use the same 1,500 test trials, but the public halves may differ, so treat the gap as approximate.

`part1_analysis.ipynb` (with `hint_part1_submission.csv` in `final/outputs/`) produces:
- `outputs/p1q2_hint_vs_midterm_test.csv`: per phase, the mean and SD of predicted success for each model, their rank correlation (Spearman), agreement at 0.5, and the train+val and 2012–13 base rates.
- `figures/p1q2_hint_vs_midterm.png`: HINT vs midterm scatter per phase.
- A table of mean predicted success by start year, to check whether either model follows the rising success rate.

**Test-set comparison** (HINT run 2026-12-09 in Colab; `outputs/hint_part1_submission.csv`, `outputs/p1q2_hint_vs_midterm_test.csv`):

| Phase | Midterm mean P(success) | HINT mean P(success) | Midterm SD | HINT SD | Spearman (midterm vs HINT) | Agree at 0.5 | Train+val success rate | 2012–13 success rate |
|---|---|---|---|---|---|---|---|---|
| I | 0.61 | **0.49** | 0.16 | 0.13 | 0.55 | 68% | 0.57 | 0.66 |
| II | 0.55 | 0.55 | 0.18 | 0.15 | 0.67 | 74% | 0.48 | 0.63 |
| III | 0.76 | 0.71 | 0.15 | 0.19 | 0.74 | 84% | 0.65 | 0.90 |

- **HINT predicts lower success in Phase I (0.49) and Phase III (0.71) than our model.** In Phase I it is even below the all-years training rate (0.57), while recent trials succeed about 66% of the time.
  If the rise in success rates continues into 2014–21, HINT's base rate is too low there, and log loss punishes that on every Phase I trial.
- **The two models rank trials only moderately alike** (Spearman 0.55 / 0.67 / 0.74). They disagree at 0.5 on 32% of Phase I trials, so they use different signals.
  Phase I is where HINT's per-phase training data is smallest, and where our pooled model borrows from Phase II.
- **HINT's Phase I predictions are less spread out** (SD 0.13): less confident there, which limits the log-loss damage when it is wrong.
- **Neither model rises with start year within 2014–18.** The midterm's year trend is capped at 2013, so it shifts the level up, not the slope.
  The 2019–21 cells have only a handful of trials each and are noise.

Why HINT loses (the points to argue in the report; the first two are backed by the table above):
- **Base rates and time shift.** Success rates rise steeply with start year (Phase III: 48% for ≤2004 trials vs 89% for 2012–13), and the test set is 2014–2021.
  HINT has no time input and was trained on its own benchmark. If its mean predicted success per phase sits well below the recent base rates, that alone costs log loss.
  The midterm's year trend was worth 0.0053 test log loss (0.59799 → 0.59274).
- **Calibration vs ranking.** If HINT and the midterm rank trials similarly (high Spearman) but HINT's log loss is worse, the gap is calibration, not ranking.
- **Spread.** Very confident deep-model predictions (many near 0 or 1) are punished hard by log loss when wrong.
- **Domain/data mismatch.** HINT was trained on a different split and preprocessing. Its BioBERT/MPNN inputs come from the course cache, and it is not adapted to our label definition or distribution.

---

## Q3. Midterm model errors by stopping reason (ground-truth labels)

**Setup.**
- The 198 annotated val trials in `stopping_reason_val.csv` all failed (label 0). 19 have more than one reason and count in each.
- Error = fraction predicted successful at p ≥ 0.5.
- Reference row: the 254 val failures with **no** stopping reason. These trials ran to completion and missed their endpoint.

**All phases (midterm final model)**, 95% Wilson CI:
| Reason | n | wrongly predicted successful | error rate | 95% CI | mean P(success) |
|---|---|---|---|---|---|
| Safety | 21 | 6 | **0.29** | [0.14, 0.50] | 0.43 |
| Funding | 9 | 3 | 0.33 | [0.12, 0.65] | 0.49 |
| Efficacy | 20 | 14 | **0.70** | [0.48, 0.86] | 0.58 |
| Recruitment | 135 | 42 | **0.31** | [0.24, 0.39] | 0.41 |
| Other | 34 | 17 | 0.50 | [0.34, 0.66] | 0.49 |
| All annotated | 198 | 70 | 0.35 | [0.29, 0.42] | 0.43 |
| *No stopping reason (ref.)* | 254 | 98 | 0.39 | [0.33, 0.45] | 0.45 |

**By phase** (error rate, with n in brackets):
| Reason | Phase I | Phase II | Phase III |
|---|---|---|---|
| Safety | 0.50 (8) | 0.11 (9) | 0.25 (4) |
| Funding | 0.25 (4) | 0.25 (4) | 1.00 (1) |
| Efficacy | 1.00 (1) | 0.73 (11) | 0.62 (8) |
| Recruitment | 0.38 (24) | **0.22 (90)** | **0.62 (21)** |
| Other | 0.50 (4) | 0.40 (20) | 0.70 (10) |
| All annotated | 0.42 (36) | 0.26 (121) | **0.59 (41)** |
| No stopping reason | 0.36 (28) | 0.30 (144) | 0.55 (82) |

Original LR, pooled, for reference: Safety 0.38, Funding 0.44, Efficacy 0.60, Recruitment 0.37, Other 0.47, all annotated 0.39.
The midterm final model is better on every category except Efficacy and Other, which differ by 1–2 trials.

**Insights**
1. **Efficacy failures are the blind spot: 70% are predicted successful, twice the rate of the other categories.**
   Their mean predicted P(success) is 0.58, as high as for the average val trial (0.57, most of which succeed), versus 0.41 for Recruitment failures.
   Whether a drug works is decided by the trial itself, and the registration text, drug and disease give little signal for it.
   These trials look like well-designed trials of plausible drugs. That is why they were run.
2. **Recruitment (68% of annotated failures) and Safety are caught best (about 30% error).**
   Recruitment risk is visible in the eligibility design: long, restrictive criteria, many exclusion bullets and lab thresholds. The TF-IDF and design features see this.
   Safety failures benefit from drug and disease history (`hist`): drugs and conditions with a poor track record.
3. **Phase drives the error more than reason does.**
   - Phase III: 59% error on annotated failures (Recruitment 62%).
   - Phase II: 26% (Recruitment only 22%).
   - Phase III has a 66% success base rate and is calibrated, so a failing Phase III trial needs strong evidence to go below 0.5. The threshold, not the ranking, is what fails (see Q4).
   - The same Recruitment signal works in Phase II, so the problem is the operating point, not missing features.
4. **Small cells.** Funding (n = 9), Efficacy (20) and Safety (21) have CIs ±0.2–0.3 wide, and per-phase cells of 1–8 trials are anecdotal.
   Only All annotated, Recruitment and the No-reason reference support firm conclusions.
5. **Annotated vs un-annotated failures look alike (0.35 vs 0.39).** Stopped trials are not easier to detect than completed-but-negative trials, except for recruitment-driven stops in Phase II.

**Were the midterm's conclusions right?** The midterm used Part 1 *predicted* reasons for 171 of these 198 trials.
- On those 171, all 5 labels matched the ground truth exactly for 79.5% of trials.
- Per-reason precision/recall: Recruitment 0.98/0.94, Efficacy 0.75/0.90, Safety 0.75/1.00, Other 0.60/0.72, Funding 0.67/0.57.
- Same model, pooled error rates, Part 1 labels → ground truth:

| Reason | Part 1 labels | Ground truth |
|---|---|---|
| Safety | 0.37 (n = 27) | 0.29 (n = 21) |
| Funding | 0.00 (n = 8) | 0.33 (n = 9) |
| Efficacy | 0.63 (n = 24) | 0.70 (n = 20) |
| Recruitment | 0.30 (n = 130) | 0.31 (n = 135) |
| Other | 0.58 (n = 40) | 0.50 (n = 34) |

- **The big conclusions hold:** Recruitment is caught best, and Efficacy is the worst category (now even worse).
- **The noisy categories move:** Funding went from "never wrong" to 33%, and Safety improved. These were exactly the categories with the weakest Part 1 F1, so the midterm's caveat was justified.

Figure: `figures/p1q3_error_by_reason.png`. CSVs: `outputs/p1q3_error_by_reason.csv`, `p1q3_part1_label_accuracy.csv`, `p1q3_midterm_vs_groundtruth.csv`.

---

## Q4. Beyond log loss

**Why.** Log loss mixes two different questions:
- **Ranking:** are failures scored below successes?
- **Calibration:** do the probabilities mean what they say?

It also does not answer the decision question: *how many doomed trials would we flag, and how many good ones would we wrongly stop?*
We therefore report three views per phase on val, all in `outputs/p1q4_metrics.csv`:
1. **Ranking:** ROC-AUC, plus PR-AUC with **failure as the positive class**. Failures are the costly outcome, so the usual success-positive PR-AUC flatters a model in a success-heavy phase.
2. **Calibration:** Brier score, Brier skill vs a constant per-phase base-rate forecast, ECE (10 equal-mass bins), and reliability diagrams.
3. **Decisions:** recall on failures vs recall on successes, at threshold 0.5 and at a **base-rate threshold**. The base-rate threshold predicts success only if p is above the phase's training success rate (0.57 / 0.48 / 0.65). It is fixed in advance, with no tuning on val.

| Midterm final model (val) | Phase I | Phase II | Phase III | mean | original LR mean |
|---|---|---|---|---|---|
| Log loss | 0.580 | 0.599 | 0.526 | 0.568 | 0.589 |
| Log loss of base-rate forecast | 0.683 | 0.692 | 0.640 | 0.672 | 0.672 |
| ROC-AUC | 0.763 | 0.735 | 0.784 | 0.761 | 0.736 |
| PR-AUC, failure positive (chance = fail rate) | 0.698 (0.43) | 0.748 (0.53) | **0.617 (0.34)** | 0.688 | 0.663 |
| Brier skill vs base rate | 0.20 | 0.17 | 0.21 | 0.19 | 0.16 |
| ECE | 0.087 | 0.041 | 0.050 | 0.059 | 0.062 |
| Mean predicted vs actual success | 0.56 / 0.57 | 0.48 / 0.47 | 0.66 / 0.66 | | |
| Failures caught @ 0.5 | 0.61 | 0.72 | **0.44** | 0.59 | 0.54 |
| Successes kept @ 0.5 | 0.80 | 0.61 | 0.86 | 0.76 | 0.75 |
| Failures caught @ base-rate threshold | 0.72 | 0.66 | **0.73** | 0.71 | 0.64 |
| Successes kept @ base-rate threshold | 0.67 | 0.65 | 0.74 | 0.69 | 0.68 |

**What this reveals beyond log loss**
1. **The model is well calibrated, so its log loss is mostly about ranking.**
   - Mean predicted success matches the actual rate in every phase (within 0.01). ECE is 0.04–0.05 in Phases II and III.
   - Phase I's 0.087 ECE is mostly noise: 149 trials, about 15 per bin (`p1q4_reliability.png`).
   - So better log loss now has to come from better ranking, not recalibration. This is useful for Part 2.
2. **Log loss hides how much of the gain over "just predict the base rate" there is, and where.**
   Brier skill is about 0.2: the model removes about 20% of the base-rate forecast's squared error. It is useful but far from decisive.
   The original LR to stack improvement shows up as Brier skill 0.16 → 0.19 and failure-PR-AUC 0.66 → 0.69.
3. **Phase III has the best ROC-AUC (0.78) but the worst failure detection.**
   - At 0.5 it catches only 44% of Phase III failures, versus 72% in Phase II.
   - Failure-positive PR-AUC is lowest in Phase III (0.62), even though Phase III has the best AUC.
   - Log loss (Phase III is the *best* phase, 0.526) completely hides this. The cause is the 66% base rate combined with a fixed 0.5 cut-off.
4. **Moving the threshold to each phase's base rate, chosen without looking at val, almost equalises failure detection across phases** (0.72 / 0.66 / 0.73).
   In Phase III it catches 29 percentage points more failures (0.44 → 0.73) and keeps 12 points fewer successes (0.86 → 0.74). See `p1q4_operating_points.png`.
   - A sponsor who cares more about not funding doomed trials would pick this point.
   - A metric like log loss, which ignores the decision, cannot express that trade-off.

Figures: `figures/p1q4_reliability.png`, `figures/p1q4_operating_points.png`.

---

## Suggested figures for the report (6-page limit)
- `p1q3_error_by_reason.png` (must-have for Q3).
- `p1q4_operating_points.png` (best single Q4 figure), or `p1q4_reliability.png` if space allows.
- `p1q2_hint_vs_midterm.png` once HINT is run (optional).

## References (Part 1)
- Fu et al. 2022, HINT, *Patterns* 3(4):100445.
- Lee et al. 2020, BioBERT.
- Gilmer et al. 2017, MPNN.
- Choi et al. 2017, GRAM.
- Kipf & Welling 2017, GCN.
- Srivastava et al. 2015, highway networks.
- Wilson 1927 (score interval).
- Brier 1950.
- Guo et al. 2017 (calibration, ECE).
- Platt 1999.
- Wolpert 1992 (stacking).
