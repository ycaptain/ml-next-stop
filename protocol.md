# April test plan

This is a local analysis plan fixed before fetching the April 2025 event file in this study. It is not a public preregistration.

Train only on the same November 2024 through January 2025 sample (90,000 legs), with the original February model settings. Use the original 64/32 ReLU network with absolute loss, Adam, 0.001 step size, 0.0001 decay, batch 512, 29 epochs and seed 6140. Do not refit on February or March. Estimate the lookup by the training median of delay change for (origin, destination, exact planned running seconds), backing off to the pair median and then global median.

After examining February and March, the development-fold comparison used cutoffs 1, 2, 5, 10, 20. Use the one-match cutoff. With one or more exact matches, use the lookup. When no match exists, use the original neural forecast. Apply unchanged event screening and deterministic sampling to 30,000 April legs.

Primary comparison: duration lookup MAE minus hybrid MAE on the entire April sample, in seconds. Report a 95% paired percentile interval using 10,000 resamples of whole service dates with seed 6140, weighted by leg counts. Secondary: results within the unmatched group, RMSE, and counts of absolute errors above 300 seconds. Show the network and persistence as comparators. Retain unfavorable results and do not tune on April.
