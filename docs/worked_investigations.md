# Worked investigations

Three real alerts from the 200-alert evaluation, shown with the template investigator (no LLM). They include a miss on purpose.

### 1. A true positive the system gets right: `1292-80AE68D00` (scatter-gather)
Model C score 0.857. Twelve intermediate accounts each received money from one account and paid this one within 96 hours. The scatter-gather check matched at size 12, a strong match, so the recommendation is **escalate** with high confidence. Every sentence verifies against the database, and the graph shows the alerted account (red) as the collector with the cited transfers in orange. This alert crashed the first evaluation run (duplicate transaction ids in the scatter-gather query), which is how the bug was found.

| summary | graph |
|---|---|
| ![summary](screenshots/tp_1_summary.png) | ![graph](screenshots/tp_2_graph.png) |

### 2. A high-scoring false positive: `311717-8073D0510`
Model C score 0.888, label: no laundering. The top score drivers are the ACH share and self-transfers. The transfers show one payment and **no pattern check matched**, so the recommendation is **needs more information** with low confidence, and the reason says the score is high but nothing corroborates it. This is the behaviour a reviewer should want: a high score alone is not treated as evidence.

| summary | model score drivers |
|---|---|
| ![summary](screenshots/fp_1_summary.png) | ![score](screenshots/fp_4_score.png) |

### 3. A true positive the system misses: `11642-80E58F320` (gather-scatter)
Model C score 0.244. This account sent one payment into a hub (`29685-80F576BB0`), the centre of a gather-scatter attempt in which nine accounts each paid the hub. The typology checks are anchored on the account being investigated, and this account is a leaf of the structure, so nothing matched. The score is below 0.25, so the template recommends **close**. That is wrong.

The summary does cite the payment to the hub, but the template never follows that counterparty. Running the checks on the hub shows a fan-in of 11 accounts, which is weak evidence under the system's own rules, and the paying-out half of the pattern had not happened yet at the alert time. So even a better investigator would have found suggestive evidence at best. This is the failure behind "26 of 100 true positives wrongly closed", and the reason the model document tells analysts never to rely on a "close". Whether the LLM agent follows counterparties is a question for its evaluation.

| summary | typology tab |
|---|---|
| ![summary](screenshots/miss_1_summary.png) | ![typology](screenshots/miss_3_typology.png) |
