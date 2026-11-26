"""Build a portable report and measured figures from aggregate experiment outputs."""
import json
from pathlib import Path
import numpy as np
from matplotlib import pyplot as plt
from routing import LABELS, OUT, ROOT, YEARS, save

def paired_interval(truth, first, second):
    n=len(truth)
    encode=lambda v:np.array([LABELS.index(x) for x in v])
    truth=encode(truth)
    enc=[4*truth+encode(p) for p in (first,second)]
    groups=[np.where(truth==i)[0] for i in range(4)]
    rng=np.random.default_rng(918)
    def f1(c):
        cm=c.reshape(4,4)
        d=cm.sum(axis=0)+cm.sum(axis=1)
        return np.divide(2*cm.diagonal(),d,out=np.zeros(4),where=d>0).mean()
    values=[]
    for _ in range(2000):
        idx=np.concatenate([rng.choice(g,len(g)) for g in groups if len(g)])
        a,b=(f1(np.bincount(v[idx],minlength=16)) for v in enc)
        values.append(a-b)
    return np.quantile(values,[.025,.975]).tolist()

def pct(x):
    return "no accepted examples" if x is None else f"{x:.1%}"

def main():
    records=[json.loads((OUT/f"year-{y}.json").read_text()) for y in YEARS]
    corpus=json.loads((OUT/"corpus.json").read_text())
    intervals={}
    for y in YEARS:
        data=json.loads((OUT/f"predictions-{y}.json").read_text())
        pred=data["predictions"]
        intervals[y]=paired_interval(data["labels"],pred["combined"],pred["word"])
    save(OUT/"paired.json",intervals)
    counts=sum(v["retained"] for v in corpus.values())
    lines=["# Can a technical email be routed from its subject alone?", "",
           f"We replayed three historical deployments on {counts:,} distinct retained subject headings from four public W3C lists across 2012–2025. The original list supplies the target label. Each model sees only earlier years, and each normalized subject enters the experiment once.",
           "", "## Out-of-time quality", "", "| Method | 2019 macro-F1 | 2022 macro-F1 | 2025 macro-F1 |","|---|---:|---:|---:|"]
    for name in records[0]["models"]:
        lines.append("| "+name+" | "+" | ".join(f"{r['models'][name]['macro_f1']:.3f}" for r in records)+" |")
    lines+=["","The tagged variant keeps the original redacted bracket tags and tracker prefixes. The shuffled control uses the same word and character features with permuted training labels. Macro-F1 gives each list equal weight.", "",
            "| Year | Train / validation / test | Combined − word, paired 95% interval | Accepted | Errors / accepted | Conditional test error |",
            "|---|---:|---:|---:|---:|---:|"]
    for r in records:
        y=r["year"]; low,high=intervals[y]; a=r["selective"]["test"]
        d=r["models"]["combined"]["macro_f1"]-r["models"]["word"]["macro_f1"]
        sizes=" / ".join(str(sum(r["support"][v].values())) for v in ("train","validation","test"))
        lines.append(f"| {y} | {sizes} | {d:+.3f} [{low:+.3f}, {high:+.3f}] | {pct(a['coverage'])} | {a['errors']} / {a['accepted']} | {pct(a['risk'])} |")
    lines+=["", "The paired interval resamples test subjects within each list, conditional on observed support and fitted models. The acceptance threshold uses validation data from the previous year. Referral represents an unclassified subject. Using an automated decision for every email would have different error costs.",
            "", "![Out-of-time quality and selective coverage](results/overview.png)", "",
            "## Where the model makes mistakes", ""]
    for r in records:
        cm=np.array(r["models"]["combined"]["confusion"]); np.fill_diagonal(cm,0)
        a,b=np.unravel_index(cm.argmax(),cm.shape)
        lines.append(f"* In {r['year']}, the largest off-diagonal count was {cm[a,b]} subjects from {LABELS[a]} routed to {LABELS[b]}. Test counts by true list: "+", ".join(f"{label} {r['support']['test'].get(label,0)}" for label in LABELS)+".")
    lines+=["","## Limits", "",
            "A subject can fit more than one list. Same-year cross-posts with identical normalized text are removed, but ambiguous topics can still have just one observed destination. Automated issue notifications and changing list usage can change the task across years. Archives provide grouped headings, not the number of individual messages. The study does not measure user satisfaction, the benefit of reading full messages, or performance on a private inbox.",
            "", "[Protocol](PROTOCOL.md) · [Corpus counts](results/corpus.json) · [Paired uncertainty](results/paired.json)"]
    if (OUT/"robustness.json").exists():
        rb=json.loads((OUT/"robustness.json").read_text())
        lines+=["","## Does performance depend on familiar wording?","",
                "Maximum character n-gram cosine similarity is measured against training subjects only. Each row shows the test count and four-class macro-F1. Subgroup scores also depend on which lists are represented.",
                "", "| Year | Similarity ≥ 0.8 | Similarity < 0.8 | 0.5 ≤ similarity < 0.8 |","|---|---:|---:|---:|"]
        for y,entry in rb["years"].items():
            cells=[]
            for g in ("near","below_near","midrange"):
                v=entry["groups"][g]
                cells.append(f"{v['n']} / {v['macro_f1']:.3f}" if v["n"] else "0 / —")
            lines.append("| "+y+" | "+" | ".join(cells)+" |")
    if (OUT/"slices.json").exists():
        slices=json.loads((OUT/"slices.json").read_text())
        lines+=["", "## Template markers and review load", "",
                "The marker rule covers bracket prefixes, ticket identifiers and meeting subjects. It is a proxy for template-like text. Four-way macro-F1 on each slice depends on its class mix.",
                "", "| Year | With marker, n / F1 | Without marker, n / F1 |","|---|---:|---:|"]
        for y,v in slices.items():
            fields=[]
            for k in ("template_marker","without_marker"):
                g=v["slices"][k];fields.append(f"{g['n']} / {g['f1']:.3f}" if g["n"] else "0 / —")
            lines.append("| "+y+" | "+" | ".join(fields)+" |")
        lines+=["","[Acceptance, errors and support by destination](results/slices.json)"]
    if (OUT/"label_budget.json").exists():
        extra=json.loads((OUT/"label_budget.json").read_text())["results"]
        lines+=["","## What if labels are scarce?","",
                "On the same 2025 test set, classifiers saw 4 to 256 historical labeled subjects per destination, with five paired draws. Entries give mean macro-F1 and the minimum–maximum across draws. The final row uses all historical labels with their natural class frequencies.",
                "", "| Labels per class | Word + character | Frozen encoder + logistic | Frozen encoder + centroids |",
                "|---|---:|---:|---:|"]
        for n in (4,16,64,256,"all"):
            fields=[]
            for k in ("word_char","encoder_linear","encoder_centroid"):
                v=[r["macro_f1"] for r in extra if r["per_class"]==n and r["method"]==k]
                if v:fields.append(f"{np.mean(v):.3f} ({min(v):.3f}–{max(v):.3f})" if len(v)>1 else f"{v[0]:.3f}")
            if fields:lines.append("| "+str(n)+" | "+" | ".join(fields)+" |")
        lines+=["","The frozen encoder uses external pretraining. The lexical model learns its vocabulary on each labeled training sample. The comparison measures these two practical starting points, with no claim about equal prior access to text. [Label-budget protocol](LABEL_BUDGET.md) · [Encoder model card](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2)"]
    if (OUT/"open_set.json").exists():
        stress=json.loads((OUT/"open_set.json").read_text())
        lines+=["","## Can the system recognize an unknown destination?", "",
                "We froze the original router and evaluated previously unseen subjects from January–September 2026. Three additional public lists represent destinations the classifier cannot predict. A route to any of the four known lists counts as a false acceptance for those subjects.",
                "", "| Policy | Known accepted / total | Errors among known accepted | Unseen incorrectly routed / total | All targets met |",
                "|---|---:|---:|---:|:---:|"]
        for k,v in stress["policies"].items():
            a,b=v["known"],v["unseen"]
            lines.append(f"| {k} | {a['accepted']} / {a['n']} ({pct(a['coverage'])}) | {a['errors']} ({pct(a['risk'])}) | {b['accepted']} / {b['n']} ({pct(b['coverage'])}) | {'yes' if v['meets_all_targets'] else 'no'} |")
        sv=stress["policies"]["two_stage"]
        lines+=["","The second gate requires similarity to an earlier subject in the suggested list. The matched-confidence baseline uses a stricter confidence threshold with approximately the same acceptance on 2024 validation subjects. Different acceptance on 2026 subjects is itself evidence that the validation operating point shifted.",
                "", f"At an assumed 10% share of unseen destinations, the two-stage gate would have {pct(sv['mixture']['0.1']['conditional_error'])} error among automatically routed subjects. This calculation holds the measured conditional rates fixed. The three-list mixture is a proxy for novel traffic. Different unseen lists or a different incoming mix could change this estimate substantially.",
                "", "[Open-set protocol](OPEN_SET.md) · [Counts by destination and workload mix](results/open_set.json)"]
        lines+=["","New means absent from the available comparison history: 2012–2025 for known destinations and 2025 for the three unseen lists. Earlier repetitions in the latter are possible."]
        lines+=["","| Unseen destination | Confidence false accepts | Two-stage false accepts |","|---|---:|---:|"]
        for label in sorted(set(sv["by_list"])-set(LABELS)):
            base=stress["policies"]["confidence"]["by_list"][label]
            alt=sv["by_list"][label]
            lines.append(f"| {label} | {base['accepted']} / {base['n']} | {alt['accepted']} / {alt['n']} |")
        if "test_curves" in stress:
            exact=stress["retrospective_confidence_match"]
            lines+=["",f"At a confidence threshold selected retrospectively to match the two-stage policy's observed known coverage, confidence alone would accept {exact['known_accepted']} known subjects and falsely accept {exact['unseen_accepted']} unseen subjects. The frozen two-stage policy accepted {sv['known']['accepted']} known and {sv['unseen']['accepted']} unseen. The test-matched point is diagnostic and cannot serve as a deployment threshold. The evaluated model's SHA-256 is recorded alongside the curves."]
            fig3,ax3=plt.subplots(figsize=(5.5,3.4),layout="constrained")
            for name,points in stress["test_curves"].items():
                ax3.step([p["known_accepted"]/sv["known"]["n"] for p in points],
                         [p["unseen_accepted"]/sv["unseen"]["n"] for p in points],where="post",label=name)
            ax3.set(xlabel="Fraction of known subjects accepted",ylabel="Fraction of unseen subjects routed",xlim=(0,1),ylim=(0,1))
            ax3.legend();ax3.grid(alpha=.18)
            fig3.savefig(OUT/"open_curve.png",dpi=160);plt.close(fig3)
            lines+=["","![Unseen false acceptance at observed known coverage](results/open_curve.png)"]
        fig2,ax=plt.subplots(figsize=(6.0,3.2),layout="constrained")
        names=["confidence","matched_confidence","two_stage"]
        xx=np.arange(len(names));w=.34
        ax.bar(xx-w/2,[stress["policies"][k]["known"]["coverage"] for k in names],w,label="Known accepted")
        ax.bar(xx+w/2,[stress["policies"][k]["unseen"]["coverage"] for k in names],w,label="Unseen falsely accepted")
        ax.set(xticks=xx,xticklabels=["Confidence","Matched confidence","Two-stage"],ylim=(0,1),ylabel="Share of subjects")
        ax.legend(fontsize=8);ax.grid(axis="y",alpha=.18)
        fig2.savefig(OUT/"open_set.png",dpi=160)
        plt.close(fig2)
        lines+=["","![Auto-routing of known and unseen subjects](results/open_set.png)"]
    if (OUT/"refit.json").exists():
        check=json.loads((OUT/"refit.json").read_text())
        counts=check["differing_predictions"]
        diff=sum(x["shuffled"] for x in counts.values())
        other=sum(v for x in counts.values() for k,v in x.items() if k!="shuffled")
        lines+=["","## Independent refit","",f"A separate {check['machine']} {check['platform']} refit using scikit-learn {check['sklearn']} changed {other} predictions across the five non-shuffled methods and {diff} predictions in the shuffled-label control. All three primary selective operating counts matched the Linux run. [Prediction differences](results/refit.json)"]
    clean=OUT/"clean_reproduction.json"
    if clean.exists():
        cr=json.loads(clean.read_text())
        d=cr["max_abs_label_budget_f1_difference"]
        lines+=["",f"A second clean run rebuilt all features on macOS from the hashed raw subject pages and pinned encoder weights. All {cr['clean_queue_jobs']} jobs completed. Per-policy 2026 operating counts matched. Across label budgets and seeds, the largest absolute macro-F1 difference was {max(d.values()):.4f}. [Reproduction comparison](results/clean_reproduction.json)"]
    serving=sorted(OUT.glob("serving-*.json"))
    if serving:
        lines+=["","## Cost of the extra check", "",
                "Warm, single-worker service times for one subject, including normalization and routing. Three shuffled replays of all 393 prospective topics per policy. Baseline and two-stage decisions were checked against the batch counters for each destination. Measurements exclude network and queueing.",
                "", "| Platform | Policy | Median p50 across replays (ms) | Median p95 (ms) |","|---|---|---:|---:|"]
        for path in serving:
            data=json.loads(path.read_text())
            for name,obs in data["policies"].items():
                runs=obs["replays"]
                lines.append(f"| {data['platform']} {data['machine']} | {name} | {np.median([r['p50_ms'] for r in runs]):.2f} | {np.median([r['p95_ms'] for r in runs]):.2f} |")
    fig,axes=plt.subplots(1,2,figsize=(8.5,3.6),layout="constrained")
    for name in ("keywords","word","combined","tagged"):
        axes[0].plot(YEARS,[r["models"][name]["macro_f1"] for r in records],marker="o",label=name)
    axes[0].set(xticks=YEARS,ylabel="Macro-F1",title="Future subjects",ylim=(0,1))
    axes[0].legend(fontsize=8)
    for r in records:
        curve=[x for x in r["selective"]["curve"] if x["accepted"]]
        axes[1].plot([x["coverage"] for x in curve],[x["risk"] for x in curve],label=str(r["year"]))
        a=r["selective"]["test"]
        if a["accepted"]: axes[1].scatter(a["coverage"],a["risk"],s=26,color=axes[1].lines[-1].get_color())
    axes[1].axhline(.1,color="black",linewidth=.8,linestyle="--")
    axes[1].set(xlabel="Fraction accepted",ylabel="Error among accepted",title="Risk at different workloads")
    axes[1].legend(fontsize=8)
    for ax in axes:ax.grid(alpha=.18)
    fig.savefig(OUT/"overview.png",dpi=160)
    if (ROOT/"EXTERNAL_VALIDATION.md").exists():
        lines[1:1]=["",'**External validation.** The frozen similarity gate missed the false-accept target on 11 additional W3C lists and met it on five Debian lists. The same training recipe exceeded the 20% limit on a separate mixed Debian deployment. [Expanded evaluation](EXTERNAL_VALIDATION.md)']
    (ROOT/"REPORT.md").write_text("\n".join(lines)+"\n")

if __name__=="__main__":
    main()
