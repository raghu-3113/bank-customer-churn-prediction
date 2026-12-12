# Where the forest makes mistakes

Run `python audit.py` with the reviewed CSV to reproduce aggregate counts on the 2,000-row holdout. The saved forest predicts churn above 50%. A false negative is a missed churner. A false positive is a flagged customer who stayed.

| Group | Churners | Missed | Miss rate | Customers who stayed | False positives | False positive rate |
|---|---:|---:|---:|---:|---:|---:|
| Age 18–34 | 50 | 47 | 94.0% | 694 | 2 | 0.3% |
| Age 35–49 | 233 | 137 | 58.8% | 753 | 23 | 3.1% |
| Age 50–92 | 124 | 42 | 33.9% | 146 | 11 | 7.5% |
| Female | 233 | 126 | 54.1% | 697 | 16 | 2.3% |
| Male | 174 | 100 | 57.5% | 896 | 20 | 2.2% |
| France | 175 | 111 | 63.4% | 846 | 15 | 1.8% |
| Germany | 151 | 67 | 44.4% | 353 | 19 | 5.4% |
| Spain | 81 | 48 | 59.3% | 394 | 2 | 0.5% |

Each customer appears once in each breakdown. The model rarely flags younger customers and misses most younger churners. The youngest group has only 50 churn events. Group differences alone cannot establish discrimination or its causes.

## Do the scores match observed churn?

| Score interval | Customers | Mean score | Observed churn |
|---|---:|---:|---:|
| 0–20% | 1,300 | 8.2% | 6.5% |
| Above 20% through 40% | 402 | 27.9% | 25.6% |
| Above 40% through 60% | 135 | 48.9% | 54.8% |
| Above 60% through 80% | 96 | 69.8% | 82.3% |
| Above 80% through 100% | 67 | 86.5% | 100.0% |

The top bin contains just 67 customers. Do not interpret a high score as a guarantee. Before release for operational use, compare calibration methods on training folds, specify acceptable error rates and outreach costs, and evaluate once on a later cohort. This project has no later cohort or randomized intervention outcomes.
