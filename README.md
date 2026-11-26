# When should an email router ask for human review?

A technical email classifier reached **0.901 macro-F1** on held-out 2025 subjects from four known W3C mailing lists. The harder question is what happens when the correct destination is missing from the model. On a mixed Debian test, **45.4% of automatic assignments were wrong**, even though the error among accepted subjects from known destinations was only **3.7%**.

![False acceptance of unfamiliar subjects on three external panels, with a 20 percent error limit](results/external-routing.png)

### How routing works

A word- and character-level TF-IDF classifier proposes a destination. A low confidence score sends the subject to review. An optional second check uses a frozen MiniLM encoder to compare it with earlier subjects from the proposed destination. Training, threshold selection and testing use successive time periods. The original mailing list supplies a proxy label; several lists may be reasonable destinations for an ambiguous subject.

| Evaluation of the two-stage rule | Unfamiliar subjects routed in error | What changed |
|---|---:|---|
| Expanded W3C panel, 11 new lists | 216 / 677 (31.9%) | Model and thresholds frozen |
| Debian panel, five new lists | 54 / 917 (5.9%) | Same W3C model, different organization |
| Mixed Debian panel, eight other lists | 1,959 / 3,985 (49.2%) | Recipe refitted on four Debian destinations, tested with four new ones |

The target was at most **20%** false acceptance. It held for the five-list Debian panel. On the mixed Debian test, a confidence-only rule at similar known coverage reduced false acceptance to **39.5%**, outperforming the similarity check while still missing the target. The observed mix contained 7,037 unique subjects; its class proportions reflect the selected public lists. [External evaluations, protocols and per-list counts](EXTERNAL_VALIDATION.md)

### Historical performance

The original experiment replays deployments in 2019, 2022 and 2025. It compares lexical baselines, measures the cost of sending uncertain mail to review, and tests how much a pretrained encoder helps when labels are scarce. [Full report](REPORT.md) · [Temporal protocol](PROTOCOL.md) · [Label-budget experiment](LABEL_BUDGET.md)

![Historical classification quality and error versus the share routed automatically](results/overview.png)

### Verify or reproduce

Check saved confusion matrices, coverage, error counts and the expanded W3C evidence without training or network access:

```sh
python3 audit.py
python3 external_stress/audit.py
```

To rebuild the original study on Linux and try the local router:

```sh
python3.14 -m venv .venv
. .venv/bin/activate
pip install -r requirements.txt
OPENBLAS_NUM_THREADS=3 OMP_NUM_THREADS=3 MPLBACKEND=Agg python run.py
python demo.py --open-set "How does CSS grid layout affect font sizing?"
```

The collector uses public subject indexes. The demo returns a proposed destination or a referral for review. Each external panel has separate collection and replay instructions. [External reproduction guide](EXTERNAL_VALIDATION.md)
