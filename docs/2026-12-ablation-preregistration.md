# Pre-registration: ablation controls for RQ2 (v0.4)

Written 10 December 2026, **before** any of the runs below were trained or evaluated.
The commit that adds this file is the time stamp. Nothing in this plan may be changed
after the first test evaluation of a new variant; any deviation is reported as a deviation.

## 1. Why

The manuscript's two ablations do not isolate what RQ2 asks about (internal ARS review, 24 Nov 2026):

* **Tag ablation** (`full` vs `no_content`, NDCG@20 −8.0 %). Removing the tag branch removes
  (a) tag information, (b) model capacity (first fusion layer 192 → 128 inputs) and
  (c) a 2023 store snapshot that postdates the test year. (a) and (b) are not separated.
* **Auxiliary-task ablation** (`full` vs `single_task`, +9.5 % without the task). The target
  `hours` is (i) lifetime playtime at crawl time, not at review time, and (ii) under the
  dataset author's parser (`re.findall(r"([\d.]+) hrs on record")`, commit d684c30) a value
  such as "1,234.5" is stored as 234.5, i.e. values ≥ 1,000 h wrap into [0, 1000). The
  ablation cannot tell "the auxiliary task hurts" from "this defective target hurts".

## 2. New variants (two, no others)

Both use exactly the `final_selected.yaml` of the original final runs (same learning rate,
weight decay, α = 0.5, negatives, epochs, early stopping, selection on validation NDCG@20)
and seeds 0–4. Only the `--variant` differs.

### E1 `shuffled_content` — capacity-matched tag control
* Architecture identical to `full` (tag branch and playtime head present).
* Before training, the rows of the binary game × tag matrix are permuted across catalog games
  with `numpy.random.default_rng(10_000 + seed).permutation(n_items)`. Each game receives another
  game's tag vector. Tag vocabulary, tag frequencies and the number of tags per vector are
  preserved; the link between a game and its own tags is destroyed. The permuted matrix is
  stored in the checkpoint (model buffer `tags`).
* Contrast **C1 = full − shuffled_content**: information supplied by the game's own tags at
  equal capacity. **C2 = shuffled_content − no_content**: effect of the extra capacity / random
  item code alone.
* Not separable by any experiment here: whether the information in C1 comes from the 2023
  snapshot postdating the test year. This stays a stated limitation.

### E2 `clean_target` — auxiliary task with a wrap-robust target
* Architecture and loss identical to `full`. The L1 playtime loss is computed only on training
  rows of games that pass the rule below (all other rows still enter the ranking loss).
* **Rule (fixed now):** for every catalog game, take its training-year rows (2010–2020) with
  recorded hours > 0 (the rows that enter the regression loss in `full`). Keep the game for the
  regression loss if the 99th percentile of their recorded hours is **< 500 h**; games with no
  such rows contribute nothing either way.
* Rationale: if a fraction q of a game's rows truly exceeds 1,000 h, wrapping spreads them over
  [0, 1000), so about q/2 of the rows land in [500, 1000). A kept game has < 1 % of rows ≥ 500 h,
  hence q < 2 %: at most about 2 % of the kept rows can be wrapped values. The rule uses training
  years only, so it adds no test-period information. It does **not** remove post-review
  accumulation (hours are crawl-time totals); that stays a limitation of any target built from
  this field.
* The number of excluded games and the share of regression rows removed are logged in
  `training.json` and reported in the paper.
* Contrasts: **C3 = clean_target − single_task** (does the auxiliary task still cost ranking
  accuracy with a clean target?) and **C4 = clean_target − full** (did cleaning the target help?).

## 3. Outcomes and analysis

* Primary metric: NDCG@20 on the 2022 test year, positive relevance, all 304,199 evaluated users,
  full training catalog (unchanged protocol). Secondary: Recall@20 (positive relevance) and
  NDCG@20 (any-review relevance). Each checkpoint is evaluated on test once (test registry).
* Primary family (Holm-adjusted together): C1, C2, C3, C4, and the two original contrasts
  re-analysed, C5 = full − no_content and C6 = full − single_task. Six contrasts.
* For each contrast, report:
  1. Seed-level **Welch t-test** on the five seed means of each model (no seed pairing; seeds of
     different variants share no randomness that would justify pairing). Also a two-sided exact
     permutation test over all 252 splits of the ten seed means.
  2. **Hierarchical bootstrap** (10,000 replicates): resample the five seeds of each model with
     replacement and, independently, the 304,199 users with replacement (the same user draw for
     both models in a replicate, since users are shared); statistic = difference of means.
     Report the 95 % percentile interval.
  3. Mean difference on the raw scale and relative to `full`.
* Interpretation of C3 is fixed in advance with an equivalence margin of **±0.0016** NDCG@20
  (half of the observed full − single_task gap, 0.0031):
  * bootstrap CI entirely below −0.0016 → "the auxiliary task still reduces ranking accuracy
    with the clean target";
  * CI entirely inside [−0.0016, +0.0016] → "with the clean target the auxiliary task neither
    helps nor hurts at this margin" (equivalence);
  * CI entirely above +0.0016 → "the auxiliary task helps with the clean target";
  * otherwise → "inconclusive at five seeds".
* **Seed extension (fixed now):** if C3 is "inconclusive", train seeds 5–9 for `clean_target`
  and `single_task` only, and report both the 5-seed and the 10-seed result. No other extension.

## 4. What is not done

* No re-tuning of the new variants (same selected hyperparameters as the original runs; reported
  as a limitation, as for the original ablations).
* No α sweep: the auxiliary-task conclusion is stated for α = 0.5.
* No additional cleaned-target definitions. If E2 behaves unexpectedly, that is reported, not
  replaced by another rule.

## 5. Descriptive hours audit (no training)

`scripts/hours_wrap_check.py` on the full `recommendations.csv`: for Dota 2 (570), CS:GO (730),
TF2 (440) and for all other games pooled, the share of rows in 10-hour bins over [0, 1000),
the share of exact 0.0 rows and of rows in [0, 1); and the same within review-year strata
(older reviews have had longer to pass 1,000 h). Expected signature of wrapping: an excess of
low and mid values for the heavy games that grows with review age, rather than a cliff at 999.9.
