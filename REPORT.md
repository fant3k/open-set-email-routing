# Can a technical email be routed from its subject alone?

**External validation.** The frozen similarity gate missed the false-accept target on 11 additional W3C lists and met it on five Debian lists. The same training recipe exceeded the 20% limit on a separate mixed Debian deployment. [Expanded evaluation](EXTERNAL_VALIDATION.md)

We replayed three historical deployments on 13,609 distinct retained subject headings from four public W3C lists across 2012–2025. The original list supplies the target label. Each model sees only earlier years, and each normalized subject enters the experiment once.

## Out-of-time quality

| Method | 2019 macro-F1 | 2022 macro-F1 | 2025 macro-F1 |
|---|---:|---:|---:|
| majority | 0.126 | 0.134 | 0.173 |
| keywords | 0.468 | 0.574 | 0.626 |
| word | 0.718 | 0.778 | 0.923 |
| combined | 0.736 | 0.864 | 0.901 |
| tagged | 0.806 | 0.920 | 0.919 |
| shuffled | 0.184 | 0.169 | 0.199 |

The tagged variant keeps the original redacted bracket tags and tracker prefixes. The shuffled control uses the same word and character features with permuted training labels. Macro-F1 gives each list equal weight.

| Year | Train / validation / test | Combined − word, paired 95% interval | Accepted | Errors / accepted | Conditional test error |
|---|---:|---:|---:|---:|---:|
| 2019 | 11370 / 449 / 313 | +0.017 [-0.022, +0.056] | 67.7% | 23 / 212 | 10.8% |
| 2022 | 12474 / 318 / 221 | +0.086 [+0.029, +0.162] | 61.1% | 4 / 135 | 3.0% |
| 2025 | 13209 / 215 / 185 | -0.022 [-0.057, +0.008] | 92.4% | 6 / 171 | 3.5% |

The paired interval resamples test subjects within each list, conditional on observed support and fitted models. The acceptance threshold uses validation data from the previous year. Referral represents an unclassified subject. Using an automated decision for every email would have different error costs.

![Out-of-time quality and selective coverage](results/overview.png)

## Where the model makes mistakes

* In 2019, the largest off-diagonal count was 34 subjects from w3c-wai-ig routed to www-style. Test counts by true list: public-webapps 52, w3c-wai-ig 132, www-international 23, www-style 106.
* In 2022, the largest off-diagonal count was 17 subjects from w3c-wai-ig routed to www-style. Test counts by true list: public-webapps 20, w3c-wai-ig 110, www-international 10, www-style 81.
* In 2025, the largest off-diagonal count was 5 subjects from w3c-wai-ig routed to www-style. Test counts by true list: public-webapps 24, w3c-wai-ig 50, www-international 13, www-style 98.

## Limits

A subject can fit more than one list. Same-year cross-posts with identical normalized text are removed, but ambiguous topics can still have just one observed destination. Automated issue notifications and changing list usage can change the task across years. Archives provide grouped headings, not the number of individual messages. The study does not measure user satisfaction, the benefit of reading full messages, or performance on a private inbox.

[Protocol](PROTOCOL.md) · [Corpus counts](results/corpus.json) · [Paired uncertainty](results/paired.json)

## Does performance depend on familiar wording?

Maximum character n-gram cosine similarity is measured against training subjects only. Each row shows the test count and four-class macro-F1. Subgroup scores also depend on which lists are represented.

| Year | Similarity ≥ 0.8 | Similarity < 0.8 | 0.5 ≤ similarity < 0.8 |
|---|---:|---:|---:|
| 2019 | 7 / 0.722 | 306 / 0.737 | 99 / 0.822 |
| 2022 | 13 / 0.450 | 208 / 0.860 | 65 / 0.978 |
| 2025 | 9 / 1.000 | 176 / 0.895 | 60 / 0.982 |

## Template markers and review load

The marker rule covers bracket prefixes, ticket identifiers and meeting subjects. It is a proxy for template-like text. Four-way macro-F1 on each slice depends on its class mix.

| Year | With marker, n / F1 | Without marker, n / F1 |
|---|---:|---:|
| 2019 | 93 / 0.832 | 220 / 0.660 |
| 2022 | 70 / 0.962 | 151 / 0.791 |
| 2025 | 37 / 0.692 | 148 / 0.900 |

[Acceptance, errors and support by destination](results/slices.json)

## What if labels are scarce?

On the same 2025 test set, classifiers saw 4 to 256 historical labeled subjects per destination, with five paired draws. Entries give mean macro-F1 and the minimum–maximum across draws. The final row uses all historical labels with their natural class frequencies.

| Labels per class | Word + character | Frozen encoder + logistic | Frozen encoder + centroids |
|---|---:|---:|---:|
| 4 | 0.257 (0.193–0.319) | 0.511 (0.441–0.610) | 0.432 (0.346–0.498) |
| 16 | 0.429 (0.394–0.504) | 0.585 (0.453–0.653) | 0.545 (0.389–0.631) |
| 64 | 0.577 (0.446–0.706) | 0.699 (0.678–0.718) | 0.644 (0.607–0.682) |
| 256 | 0.829 (0.805–0.877) | 0.762 (0.720–0.792) | 0.675 (0.663–0.693) |
| all | 0.901 | 0.846 | 0.716 |

The frozen encoder uses external pretraining. The lexical model learns its vocabulary on each labeled training sample. The comparison measures these two practical starting points, with no claim about equal prior access to text. [Label-budget protocol](LABEL_BUDGET.md) · [Encoder model card](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2)

## Can the system recognize an unknown destination?

We froze the original router and evaluated previously unseen subjects from January–September 2026. Three additional public lists represent destinations the classifier cannot predict. A route to any of the four known lists counts as a false acceptance for those subjects.

| Policy | Known accepted / total | Errors among known accepted | Unseen incorrectly routed / total | All targets met |
|---|---:|---:|---:|:---:|
| confidence | 115 / 133 (86.5%) | 4 (3.5%) | 145 / 260 (55.8%) | no |
| two_stage | 103 / 133 (77.4%) | 1 (1.0%) | 64 / 260 (24.6%) | no |
| matched_confidence | 109 / 133 (82.0%) | 3 (2.8%) | 106 / 260 (40.8%) | no |
| refer_all | 0 / 133 (0.0%) | 0 (no accepted examples) | 0 / 260 (0.0%) | no |

The second gate requires similarity to an earlier subject in the suggested list. The matched-confidence baseline uses a stricter confidence threshold with approximately the same acceptance on 2024 validation subjects. Different acceptance on 2026 subjects is itself evidence that the validation operating point shifted.

At an assumed 10% share of unseen destinations, the two-stage gate would have 4.3% error among automatically routed subjects. This calculation holds the measured conditional rates fixed. The three-list mixture is a proxy for novel traffic. Different unseen lists or a different incoming mix could change this estimate substantially.

[Open-set protocol](OPEN_SET.md) · [Counts by destination and workload mix](results/open_set.json)

New means absent from the available comparison history: 2012–2025 for known destinations and 2025 for the three unseen lists. Earlier repetitions in the latter are possible.

| Unseen destination | Confidence false accepts | Two-stage false accepts |
|---|---:|---:|
| public-credentials | 93 / 201 | 33 / 201 |
| public-privacy | 43 / 48 | 22 / 48 |
| www-svg | 9 / 11 | 9 / 11 |

At a confidence threshold selected retrospectively to match the two-stage policy's observed known coverage, confidence alone would accept 103 known subjects and falsely accept 85 unseen subjects. The frozen two-stage policy accepted 103 known and 64 unseen. The test-matched point is diagnostic and cannot serve as a deployment threshold. The evaluated model's SHA-256 is recorded alongside the curves.

![Unseen false acceptance at observed known coverage](results/open_curve.png)

![Auto-routing of known and unseen subjects](results/open_set.png)

## Independent refit

A separate arm64 Darwin refit using scikit-learn 1.9.1 changed 0 predictions across the five non-shuffled methods and 3 predictions in the shuffled-label control. All three primary selective operating counts matched the Linux run. [Prediction differences](results/refit.json)

A second clean run rebuilt all features on macOS from the hashed raw subject pages and pinned encoder weights. All 12 jobs completed. Per-policy 2026 operating counts matched. Across label budgets and seeds, the largest absolute macro-F1 difference was 0.0013. [Reproduction comparison](results/clean_reproduction.json)

## Cost of the extra check

Warm, single-worker service times for one subject, including normalization and routing. Three shuffled replays of all 393 prospective topics per policy. Baseline and two-stage decisions were checked against the batch counters for each destination. Measurements exclude network and queueing.

| Platform | Policy | Median p50 across replays (ms) | Median p95 (ms) |
|---|---|---:|---:|
| Darwin arm64 | confidence | 0.94 | 1.05 |
| Darwin arm64 | two_stage | 4.08 | 7.35 |
| Linux x86_64 | confidence | 0.88 | 0.94 |
| Linux x86_64 | two_stage | 2.76 | 3.55 |
