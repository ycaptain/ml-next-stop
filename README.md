# Predicting Train Delays
## When does a neural network beat a timetable lookup?

Chenzhen Yao, CS 6140. This repository reproduces the project report. All forecasts estimate the **change in delay**, in seconds, between departure and the next scheduled passenger arrival. Add the current signed delay to get the predicted arrival delay. A negative change means the train recovered time.

## Reproduce

The report uses [v1.0.0](https://github.com/ycaptain/ml-next-stop/tree/v1.0.0). The default branch may change. For the reported results, [download the tagged ZIP](https://github.com/ycaptain/ml-next-stop/archive/refs/tags/v1.0.0.zip) and extract it, or clone the tag.

```sh
git clone --branch v1.0.0 --depth 1 https://github.com/ycaptain/ml-next-stop.git
cd ml-next-stop
```

From the directory containing this file, use Python 3.12, curl and a POSIX shell. The reference system used Python 3.12.6 on an Apple M2 Max CPU. The first run needs internet for the packages and about 230 MiB of public data. No token or accelerator is required. Library downloads on Linux can be substantially larger. Use a fresh environment. Allow roughly 10–20 minutes on a laptop CPU and several GB of free RAM. The independent search defaults to two workers. Set ML_JOBS=1 for lower memory, or ML_JOBS=4 on a larger machine. Timing depends on load.

```sh
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
sh run.sh
python replay.py 21039
```

For a quick logic check after installation, run `python test_rules.py -v`. These synthetic cases check strict boundary purging, station fallback and feature isolation. The full run regenerates the real held-out predictions and checks them independently. Run Python without optimization flags so assertions are active.

Use `python replay.py 21039 --list` to see ten choices. Supply any February row from 1 to 30000. The replay uses the saved prediction of the model selected in validation. It displays the scheduled train calls and observed departure. Answer y to reveal the arrival or press Enter to leave it hidden. Sample 21039 is train 1966 on February 18 with a recorded arrival of 18:29:37. This is an offline teaching example.

## From a departure to a forecast

Estimate the next arrival by adding current delay and predicted change in delay to the scheduled arrival time. Only use information available at departure. The recovered seconds in the two examples below have the opposite sign to the saved delay changes.

| Available history | Lookup D | Running-time rule R | Bounded rule B |
|---|---|---|---|
| Same directed pair and scheduled seconds | Median change for this key | D | D |
| Known pair, unseen duration | Pair median change | Pair median actual running time minus scheduled duration | Move D toward R by at most 60 seconds |
| Previously unseen pair | Global median change | D | D |

The standalone MLP always predicts. The neural fallback keeps D on exact matches and uses the MLP in the other two rows. All choices in the table depend on the training sample. Missing keys need not imply a new real-world timetable.

## Navigate the results

| Report | Script | Output under results/ |
|---|---|---|
| Data and chronological splits | data.py, train.py | counts.json, folds.json, selection.json |
| Validation and February | train.py, analysis.py | learning.pdf, daily.pdf, predictions.csv, summary.json, fit.json |
| Feature removal and loss checks | diagnostics.py, controls.py | diagnostics.json, controls.json, controls.csv |
| March lookup and paired intervals | followup.py, paired.py, figure.py | march.csv, march.json, paired.json, support.pdf |
| April hybrid test | followup.py | april.csv, april.json |
| Independent search and May retest | retune.py | search.json, refits.json, refits.csv |
| Exact lookup, fallback and sample size | history.py | history.json, rules_*.csv, *_apr.npz, *_may.npz |
| Monthly differences and post hoc diagnostic | compare.py | contrast.pdf, influence.json |
| Capped correction and route sensitivity | june.py, check_june.py | cap.json, june.csv, june.json |
| Table 6 and Figure 3 | expanded_test.py, sensitivity.py, check_validation.py | expanded.json, shuffle.json, june_history.json, sensitivity.pdf |
| Worked examples and final choice | decisions.py | decisions.json |
| Integrity checks and historical example | verify.py, check_extra.py, replay.py | Terminal output |

* The data checksums and revision are in data.py. Each count array records raw events, adjacent D-A candidates, candidates on flagged runs, remaining candidates, eligible legs and flagged runs. Sampling uses MD5 only to order rows. Integrity checks use SHA-256.
* Time and station preprocessing are refit in each training period. The original comparison uses the best validation epochs for tuning, then the rounded-up mean epoch count for the final fit. In folds.json each curve holds that fold's validation MAE in seconds.
* The additional 24 fits use fixed settings and common shuffle streams. linear_L1 and linear_L2 are Adam-trained linear controls, separate from Ridge. Rows gateK in controls.csv use lookup when training matches are at least K and the network otherwise. In controls.py, runtime_only subtracts scheduled duration from the median actual running time on every familiar pair, including exact matches. Unseen pairs use the global median change. The score triples are MAE, RMSE and count of absolute errors over 300 s. The script averages the two validation months equally.
* Read protocol.md for the April decision fixed after exploring March and revisiting development folds. The lookup uses the median change for the exact ordered pair and planned seconds, then the ordered pair, then the global median. The hybrid uses the original fitted configuration on unmatched rows only. Scripts score all comparators on the entire sample. Every later fit uses only November through January.
* The February gap arrays give comparator minus selected model, two date-bootstrap limits and the count of positive days. Follow-up files state the subtraction order explicitly. Their gap arrays give estimate, lower and upper limits. Tail gaps are in percentage points. Fit times in fit.json are seconds, ordered as training and batch prediction. Tensor conversion is part of neural fitting.

## Added experiments

Read may-plan.md for the local plan set before downloading the May events. The running-time fallback was developed after seeing April. The new comparison for February through April is exploratory. All predictors use only November 2024 through January 2025 for estimation.

1. The four linear/MLP by L1/L2 combinations each have six Adam settings. search.json contains two folds by six settings by 30 epochs, in the order in retune.GRID. Choose a single epoch and setting by minimum two-fold mean validation MAE, breaking ties by grid order then earliest epoch. The controlled experiments use a separate permutation generator so different parameter counts do not change row order. The original MLP in the fallback still uses the original training loop. refits.csv gives 12 standalone May predictions per row. Seed ranges summarize variation, not confidence bounds.
2. The three rules in history.json share exact-key predictions. For an unmatched key, original uses the pair median change, runtime_fallback (R) uses the pair median actual running time minus planned duration, and neural uses the original MLP. Both median rules fall back to the global median change on new pairs. mlp means the standalone network on every row. Each group (all, miss, seen pair with new duration, new pair) reports MAE, RMSE and count over 300 s. neural_minus_runtime_fallback reports the paired MAE difference, 95% whole-day bootstrap limits and days favoring R. Positive means lower error with R.
3. Size labels 30k through 810k are nested monthly hash prefixes in a 4:1:1 ratio. balanced is 30k per month. full includes every eligible training leg, so the month mix changes. Only 30k, 90k and 270k include refitted standalone MLPs with the original settings. NPZ arrays are in the order of the corresponding rules CSV. No prediction rows are removed from the headline result. influence.json identifies the pair with the largest absolute net error difference among May misses and reports the difference after omitting that pair for diagnosis.
4. check_extra.py checks the saved curves, independent refit errors, nested support, agreement with original predictions, fallback routing, subgroup scores and date intervals. The synthetic tests also check the running-time fallback and the common epoch rule. The history script checks the 90k training rows field by field before doing the scale comparison.

## June test

The local plan in june-plan.md was set after May and before reading June. The June script requires selection.json and uses only the two historical validation folds to select a bound on the running-time correction. In cap.json, null represents no bound. june.csv contains one prediction from each rule per test leg. The neural fallback uses the original network only when the exact match count is zero. The standalone MLP is used on every leg.

In june.json each comparison lists the mean of first minus second absolute errors, the two paired day-bootstrap limits and the number of days with a positive gap. Negative favors the first method. The comparison fixed as primary was capped minus running time across all June legs. The remaining comparisons are secondary. The deletion range excludes every directed station pair in turn with fixed models. It is a sensitivity check, not a confidence interval. check_june.py recomputes the range by explicit row filtering, separately from the aggregate calculation in june.py.

## Sensitivity analyses and figures in the final report

The final nine commands of run.sh are exploratory. They leave the original February test, replay, fallback networks and the April, May and June plans intact. Use a fresh results directory for a full run. If all earlier outputs exist, rerun only these commands from the project root.

```sh
python -u forest_grid.py
python -u long_run.py
python route_groups.py
python figures_final.py
python check_extension.py
python -u expanded_test.py
python -u sensitivity.py
python check_validation.py
python decisions.py
```

* Table 2 includes the original forest search and five extra settings. The expanded search fixes 200 trees, a leaf minimum of five and seed 6140. The first cell (depth 16, feature fraction 0.15) repeats the prior winner. In forest_grid.json, null means no explicit depth limit. The minimum two-fold MAE selects the first winning configuration. forest_feb.npy follows predictions.csv row order. That February recheck is retrospective, not another untouched test.
* Figure 1 uses epochs.pdf. At the rate and decay shared by the two selected L1 networks, long_run.py disables early stopping for both shuffles. One uses the original torch RNG for initialization and shuffling. The other uses a separate generator for shuffling, as in Section 6. long_run.json stores 3 seeds × 2 folds × 100 validation errors per shuffle. Each point averages the two folds within seed, then the seeds. The band is the seed range. Compare the minimum of this mean through 30 epochs with the minimum through 100. This check does not replace the original fold-specific epoch selection.
* Figure 2 uses groups.pdf. In coverage.json, exact means that the directed pair and scheduled seconds were in training. Changed means a known pair with a duration absent from the training sample. New means an unseen directed pair, even if both stations occur separately. The three masks partition each month. Gap is standalone MLP minus original lookup D in MAE seconds, followed by pointwise 95% paired day limits. Contribution is the sum of paired differences in a group divided by all 30,000 monthly legs. February informed the design of D. The five-month breakdown is descriptive. June tail_pp compares the capped rule minus the standalone MLP in percentage points.
* Figure 3 uses sensitivity.pdf. The earlier contrast.pdf, learning.pdf, daily.pdf and support.pdf are supplemental. Monthly fallback scores are in history.json (90k, miss) and june.json (unmatched).
* check_extension.py recomputes the search result, February error, shared curve prefixes, monthly gaps and intervals. It writes extension.json with the forest scores, epoch comparisons and pooled contributions. The sample contains 146,202 exact matches, 3,229 known pairs with an unseen duration and 569 unseen pairs across five months. These counts are numbers of legs.

## Retrospective checks in Sections 7 and 9

All three checks reuse the original months. No threshold or model is selected from these additional test scores.

* Table 6 uses expanded.json, part **additional**. expanded_test.py refits the original network and checks its batched predictions on the original sample (tolerance 0.001 seconds). It excludes departures at or before the last training arrival. Five February legs fail that check, none in the original sample. Table 1 reports eligibility before this extra time check. The sample (150,000) and additional (4,044,327) subsets are disjoint and together form expanded (4,194,327). The pooled standalone MLP minus D gaps are 1.335, 1.346 and 1.346 seconds respectively. Negative subgroup gaps favor the MLP.
* sensitivity.py compares the threshold using both shuffles in shuffle.json. Zero uses D everywhere. Matched values come from controls.json at four-decimal precision. Replay uses the original training loop with the same seeds. Both minimize validation error at one exact match. The April predictions remain unchanged.
* Figure 3 uses cap.json and june_history.json. The same 60-second limit is used at all six training sizes and allocations. A gain is R minus capped MAE, so a positive value means lower error with the cap. This reverses the sign and interval endpoints of the primary contrast in june.json. The 30,000 sampled June legs are included in the 925,813-leg estimate. The two series share days and observations.
* check_validation.py aggregates expanded_daily.csv and cap_daily.csv, checks date boundaries, compares against the original monthly scores, recomputes all 18 June intervals (10,000 whole-day draws, seed 6140), writes validation_summary.json and draws Figure 3. The daily files store counts and sums of absolute errors separately for sample and additional. Divide each sum by the matching count after pooling. The intervals are pointwise and condition on fixed fits.

## Interpreting the final choice

The primary June comparison in june.json is B minus R. The additional summary in decisions.json reports savings relative to B, so a positive MAE difference favors B. Its mlp_minus_cap_seconds values are the paired estimate and two 95% whole-day bootstrap limits. The cap_minus_mlp_tail_pp array reverses the order for large errors and uses percentage points. A positive value there means the MLP has fewer errors over five minutes.

For the original 90,000 training and 30,000 June test legs, B saved 0.203 seconds versus R, 0.383 versus D and 1.646 versus the standalone MLP. The MLP had 196 large misses versus 212 for B. The comparisons with D and the MLP are secondary. Do not pick a new rule from individual June examples.

Run python decisions.py after the main run to inspect the records used in Sections 1, 5 and 8. The illustrations_after_scoring array stores train 1966 on February 18 and train 1540 on June 1. Both were chosen after scoring. The script checks the rule on every June row and uses the existing predictions without training or changing any model.

## Reference results and reruns

Reference MAE in seconds, rounded to two decimals. February carry 41.95, Ridge 37.72, forest 39.62 and MLP 29.96. March lookup 28.62 and MLP 29.67. April lookup 28.89 and hybrid 28.72, with 813 unmatched legs. May neural fallback 28.15 and running-time fallback 28.40 on 30,000 legs (659 unmatched). June capped 28.47 and running time 28.68 with a selected cap of 60 seconds. Timings and floating point calculations may vary across platforms. verify.py derives the winner and epoch count from the validation records, checks temporal identities, recomputes held-out scores and checks the April rule row by row. Reference numbers are for comparison and are not used to fit a model.

The scripts require a new results directory. For a repeat run, keep the previous results under a different name or use a new checkout. Downloads in data/ are reused after verification. For an interrupted download, retry with a new results directory. Inspect any checksum mismatch before replacing a file.

## Sources

[RIDE Silver](https://huggingface.co/datasets/orailix/ride-silver/tree/bfecc4ad665d59fd2acf3e1f37beba2a7f94ff74), by [Elliker et al.](https://arxiv.org/abs/2606.05070), derives from Infrabel Open Data and Open-Meteo and is licensed [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). This code reconstructs and samples passenger legs from November 2024 through June 2025. Operational point names are used for display. No raw data are bundled.
