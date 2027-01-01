# Results (synthetic data only, no patient data)

- Cases: 1200 (train 800, test 400), seed 42
- Fleiss kappa, 3 raters: 0.555
- Pairwise kappa: {'rater1_rater2': 0.519, 'rater1_rater3': 0.621, 'rater2_rater3': 0.526}
- Unanimous rater agreement: 67.1% of 1200 cases
- Majority label vs hidden truth: 90.4% of 1200 cases
- Model vs majority labels (test): 72.8% of 400 cases
- Model vs hidden truth (test): 78.2% of 400 cases
- Majority vs hidden truth (test, the ceiling): 92.0% of 400 cases
- Model disagreements: 109 of 400 test cases, share by type {'clear': 30.3, 'borderline': 27.5, 'atypical': 16.5, 'low_quality': 25.7}

## By case type

| Type | n | Unanimous % | Majority vs truth % | Model disagreement % (test) |
|---|---|---|---|---|
| clear | 540 | 91.9 | 99.8 | 18.2 |
| borderline | 292 | 39.4 | 75.0 | 31.9 |
| atypical | 186 | 47.8 | 87.1 | 31.0 |
| low_quality | 182 | 57.7 | 90.7 | 41.8 |
