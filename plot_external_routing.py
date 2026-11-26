"""Render the README figure from the three published evaluation snapshots."""
import json
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

root = Path(__file__).resolve().parent

def policies(filename):
    return json.loads((root / filename).read_text())["policies"]

values = [
    policies("external_stress/aggregates.json")["two_stage"]["unseen"]["micro"],
    policies("independent-mail/aggregates.json")["joint"]["micro"],
    policies("debian-mixed/aggregates.json")["joint"]["unseen"]["coverage"],
]
labels = ["W3C · expanded panel\n677 unfamiliar subjects",
          "Debian · frozen W3C model\n917 unfamiliar subjects",
          "Debian · refitted model\n3,985 unfamiliar subjects"]
fig, ax = plt.subplots(figsize=(8.2, 3.5), layout="constrained")
ax.barh(labels, values, color=["#27668a", "#27668a", "#63558f"], height=.52)
for i, value in enumerate(values):
    ax.text(value + .008, i, f"{value:.1%}", va="center")
ax.axvline(.2, color="#983e23", linestyle="--", label="20% maximum")
ax.set(xlim=(0,.58), xlabel="Share of unfamiliar subjects automatically routed")
ax.invert_yaxis()
ax.xaxis.set_major_formatter(PercentFormatter(1))
ax.legend(loc="lower right", frameon=False)
fig.savefig(root/"results/external-routing.png", dpi=170)
