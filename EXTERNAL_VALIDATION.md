# How often does a frozen router accept mail for a new destination?

The result depends on the incoming communities. With the same trained model, confidence cutoff and similarity cutoff, false acceptance reached 31.9% on the expanded W3C panel and 5.9% across Debian lists.

| New destination panel | Unique topics | Confidence only | Confidence + similarity | Equal-list mean for two-stage |
|---|---:|---:|---:|---:|
| 11 W3C lists with eligible topics | 677 | 383 / 677 (56.6%) | 216 / 677 (31.9%) | 23.6% |
| 5 Debian lists | 917 | 336 / 917 (36.6%) | 54 / 917 (5.9%) | 11.1% |

On the expanded W3C panel the two-stage rule routed 103 of 132 known subjects, with one wrong destination, and exceeded the 20% unseen false-accept target. Even omitting any one new W3C list left the rate above target. An alternative confidence-only cutoff matched approximately on historical validation coverage yielded 38.3% false acceptance. The paired 95% interval for the two-stage difference versus this stronger control includes zero. Twelve new lists were specified; eleven contributed eligible topics. Debian covers unknown destinations only. The largest Debian list contributes 465 of the 917 subjects; read the per-list rates alongside the overall number.

Historical list membership is the reference destination. These experiments cannot determine the best semantic destination for an ambiguous topic or the true mix of mail reaching an organization. No thresholds were fitted on either new panel. Public source pages and each exclusion rule are identified in the protocols. Raw subject text is excluded from the distributable archive.

[Expanded W3C evidence and reproduction](external_stress/REPORT.md) · [Debian evidence and reproduction](independent-mail/REPORT.md)

## Transfer of the training recipe to a second organization

A separate experiment fitted the same recipe on **four other Debian destinations**, set thresholds on historical known subjects, then evaluated January–September 2026 on those destinations and four unseen Debian lists. All eight lists were separate from the earlier five-list test. The observed pool contained 3,052 known and 3,985 unseen subjects. It is a retrospective mixture of the chosen public lists; a private inbox can have a different class prior.

The two-stage policy routed 2,572 known subjects (84.3%) with 96 errors (3.7% of accepted known). It also routed 1,959 unseen subjects (49.2%, above the 20% limit). This training recipe can route historical destinations accurately while still accepting many novel destinations within the same organization. Across the whole mixed panel, 2,055 of the 4,531 automatic assignments were wrong (45.4%). The 5.9% observed when the original W3C model saw Debian as an outside organization measures a different task. [Second-organization protocol and results](debian-mixed/REPORT.md)

## Repeat the external panels

From the email project root, first reconstruct the core experiment with the pinned Linux environment in the README to obtain the exact fitted router, calibration outputs and encoder. The external scripts verify the identity of these assets. Run `python external_collect.py`, `python external_eval.py` and `python external_report.py` for the W3C panel. Run `python independent-mail/control.py --help` for the Debian collection and offline replay options. The archived W3C per-list counts and leave-one-list-out estimates can also be checked offline with `python3 external_stress/audit.py`.
