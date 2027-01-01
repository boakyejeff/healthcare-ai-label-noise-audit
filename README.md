# Healthcare AI Label Noise Audit

Author: Jeffrey Appiagyei (@boakyejeff)

Built for a Batch 14 outreach follow-up to Acceler8 Talent (Dec 2026). Synthetic data only. No patient data. This is not past employment work.

## Problem
Healthcare AI teams often train and score models against majority expert labels without auditing those labels first. If raters disagree, the majority label is a noisy reference standard, and accuracy quoted against it has a ceiling that rarely gets stated.

## Approach
- Generate 1200 synthetic clinical triage cases (seed 42) across clear, borderline, atypical, and low quality case types, with a hidden true label.
- Simulate 3 raters whose label flip rates depend on case type and rater skill.
- Compute Cohen kappa per rater pair and Fleiss kappa overall, implemented by hand in numpy.
- Train a small logistic model (gradient descent, numpy only) on majority labels for 800 cases, test on 400 cases.
- Cluster model versus majority disagreements by case type and compare scores against majority labels and against the hidden truth.

## How to run
```bash
python3 run.py
```
Writes `results.json` and `results.md`. Needs only numpy. Open `demo.html` in a browser for the visual summary, or read `summary.pdf`.

## Real results from the run
- Fleiss kappa across 3 synthetic raters was 0.555 on 1200 cases, and raters were unanimous on only 67.1% of 1200 cases.
- Majority labels matched the hidden truth on 90.4% of 1200 cases overall, but only 75.0% of 292 borderline cases, versus 99.8% of 540 clear cases.
- On 400 test cases the simple model scored 72.8% against majority labels and 78.2% against the hidden truth, while majority labels themselves reached 92.0% against truth. That last number is the ceiling a majority-label score can honestly claim.
- Model versus majority disagreements (109 of 400 test cases) ran at 41.8% of 67 low quality test cases and 31.9% of 94 borderline test cases, versus 18.2% of 181 clear test cases.
- Pairwise kappa: rater 1 vs 2 = 0.519, rater 1 vs 3 = 0.621, rater 2 vs 3 = 0.526.
- Single rater accuracy against hidden truth: 85.6%, 80.7%, and 88.9% of 1200 cases.

## Audit checklist
- Report inter-rater kappa overall and by case type before training.
- Keep a hidden adjudicated set that no rater majority can contaminate.
- Cluster model versus label disagreements by case type, image quality, and site.
- Quote accuracy against the adjudicated set, with the label ceiling stated.
- Route borderline and low quality cases to adjudication, not majority vote.

## Tie to my record
In my teledermatology clinical AI evaluation work, the derived top-1 broad-category kappa was about 0.20 (the only reported kappa is adjudication agreement, 0.821). That result is what this synthetic audit extends into a runnable form. At Handshake AI I built evaluation rubrics, failure taxonomies, and model drift memos. Jeffrey Appiagyei is a PhD candidate in Data Science and Informatics at the University of Missouri, and a 2026 World Food Prize Foundation Top Agri-food Pioneer. Portfolio: https://boakyejeff.github.io

## Limits
Synthetic raters flip labels at planted rates, so these kappa values demonstrate the audit method, not any real clinical service. The hidden truth exists only because the data is synthetic. In a real program the substitute is an adjudicated reference set, which is the point of the checklist. The model is deliberately simple; the subject is the labels, not model architecture.
