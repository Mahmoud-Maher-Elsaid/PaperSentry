"""Publication-ready figures sourced from verified experiment artifacts."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyBboxPatch

from papersentry.experiment import verified_results
from papersentry.utils.paths import local

NAVY = "#17324b"
TEAL = "#167e77"
CORAL = "#b5443d"
MUTED = "#526779"


def _style():
    plt.rcParams.update({
        "figure.facecolor": "white", "axes.spines.top": False, "axes.spines.right": False,
        "axes.labelcolor": NAVY, "text.color": NAVY, "axes.titlesize": 11, "font.size": 9,
        "xtick.color": MUTED, "ytick.color": MUTED, "savefig.dpi": 300,
    })


def _save(fig, folder: Path, name: str) -> Path:
    path = local(folder, f"{name}.png")
    fig.savefig(path, bbox_inches="tight", pad_inches=0.15, dpi=300)
    plt.close(fig)
    return path


def architecture(folder: Path) -> Path:
    fig, ax = plt.subplots(figsize=(9.2, 2.35), layout="constrained")
    ax.set(xlim=(0, 10), ylim=(0, 3))
    ax.axis("off")
    labels = ["Scientific\nclaim", "BM25 + MiniLM\nRRF retrieval", "SciBERT\nsentence ranking", "SciBERT\nverification", "Decision,\nsources and trace"]
    xs = np.linspace(0.15, 8.25, len(labels))
    for idx, (x, label) in enumerate(zip(xs, labels, strict=True)):
        ax.add_patch(FancyBboxPatch((x, 1.1), 1.55, 0.85, boxstyle="round,pad=0.10", fc="#e9f4f2", ec=TEAL))
        ax.text(x + 0.775, 1.52, label, ha="center", va="center", fontsize=9, color=NAVY)
        if idx < len(labels) - 1:
            ax.annotate("", (xs[idx + 1] - 0.04, 1.52), (x + 1.63, 1.52),
                        arrowprops={"arrowstyle": "->", "color": NAVY, "lw": 1.3})
    ax.annotate("", (2.96, 2.12), (6.93, 2.12),
                arrowprops={"arrowstyle": "->", "connectionstyle": "arc3,rad=0.26", "color": CORAL, "lw": 1.3})
    ax.text(4.95, 2.85, "Budgeted expansion and counter-evidence search", color=CORAL, ha="center")
    ax.text(0.16, 0.35, "Parallel PubMed study: TF-IDF · contextual BiLSTM · contextual SciBERT", color=MUTED)
    return _save(fig, folder, "architecture")


def confusion(matrix, labels, title, folder, name):
    fig, ax = plt.subplots(figsize=(5.3, 3.6), layout="constrained")
    image = np.asarray(matrix)
    shown = ax.imshow(image, cmap="Blues")
    for (i, j), count in np.ndenumerate(image):
        ax.text(j, i, f"{count:,}", ha="center", va="center", color="white" if count > image.max() / 2 else NAVY)
    ax.set(xticks=range(len(labels)), xticklabels=labels, yticks=range(len(labels)), yticklabels=labels,
           xlabel="Predicted", ylabel="Gold", title=title)
    ax.tick_params(axis="x", labelrotation=25)
    fig.colorbar(shown, ax=ax, shrink=0.75, label="Examples")
    return _save(fig, folder, name)


def _dataset(results, folder):
    fig, axes = plt.subplots(1, 2, figsize=(9.0, 3.15), layout="constrained")
    pub = results["data"]["pubmed_audit"]
    order = ("train", "validation", "final")
    axes[0].bar(order, [pub[split]["selected_abstracts"] for split in order], color=TEAL)
    axes[0].set(title="PubMed abstract counts", ylabel="Included abstracts")
    sci = results["data"]["scifact_audit"]["label_counts"]
    labels = ("NEI", "SUPPORT", "CONTRADICT", "MIXED")
    bottoms = np.zeros(len(order))
    for label, color in zip(labels, ("#667a8b", TEAL, CORAL, "#977ac2"), strict=True):
        counts = np.array([sci[split].get(label, 0) for split in order])
        axes[1].bar(order, counts, bottom=bottoms, label=label, color=color)
        bottoms += counts
    axes[1].set(title="SciFact claim labels", ylabel="Included claims")
    axes[1].legend(frameon=False, ncols=2)
    return _save(fig, folder, "dataset")


def _training(results, folder):
    fig, axes = plt.subplots(1, 2, figsize=(9.0, 3.3), layout="constrained")
    for name, item in results["training"].items():
        history = item["history"]
        if not history:
            continue
        epochs = [row["epoch"] for row in history]
        axes[0].plot(epochs, [row["train_loss"] for row in history], marker="o", label=name)
        axes[1].plot(epochs, [row["validation_macro_f1"] for row in history], marker="o", label=name)
    axes[0].set(title="Training cross-entropy", xlabel="Epoch", ylabel="Loss")
    axes[1].set(title="Validation model selection", xlabel="Epoch", ylabel="Macro F1", ylim=(0, 1.02))
    for ax in axes:
        ax.grid(axis="y", alpha=0.2)
        ax.legend(frameon=False, fontsize=7)
    return _save(fig, folder, "training")


def _retrieval(results, folder):
    fig, axes = plt.subplots(1, 2, figsize=(9.0, 3.3), layout="constrained")
    for name, item in results["scifact"]["retrieval"].items():
        series = item["at_k"]
        if not series:
            continue
        k = sorted(map(int, series))
        for ax, key in zip(axes, ("recall", "ndcg"), strict=True):
            ax.plot(k, [series[str(i)][key] for i in k], marker="o", label=name)
    for ax, title in zip(axes, ("Recall@K", "nDCG@K"), strict=True):
        ax.set(xlabel="K", ylabel=title, title=title, ylim=(0, 1.02))
        ax.grid(alpha=0.18)
        ax.legend(frameon=False, fontsize=7)
    return _save(fig, folder, "retrieval")


def _calibration(results, folder):
    fig, axes = plt.subplots(1, 2, figsize=(9.0, 3.3), layout="constrained")
    axes[0].plot([0, 1], [0, 1], linestyle="--", color=MUTED, linewidth=1)
    for name, item in results["pubmed"]["models"].items():
        bins = item["reliability"]
        axes[0].plot([b["confidence"] for b in bins], [b["accuracy"] for b in bins], marker=".", label=name)
        covered = [b for b in item["abstention"] if b["risk"] is not None]
        axes[1].plot([b["coverage"] for b in covered], [b["risk"] for b in covered], marker=".", label=name)
    axes[0].set(title="Reliability", xlabel="Mean bin confidence", ylabel="Accuracy", xlim=(0, 1), ylim=(0, 1))
    axes[1].set(title="Selective error", xlabel="Coverage", ylabel="Risk", xlim=(0, 1.02))
    axes[1].legend(frameon=False, fontsize=7)
    return _save(fig, folder, "calibration")


def _attribution(item, folder):
    data = item["explanation"]
    tokens = sorted(sorted(data["tokens"], key=lambda t: -abs(t["integrated_gradients"]))[:15],
                    key=lambda t: t["index"])
    fig, ax = plt.subplots(figsize=(7.5, 3.5), layout="constrained")
    values = [token["integrated_gradients"] for token in tokens]
    ax.barh(range(len(tokens)), values, color=[TEAL if x >= 0 else CORAL for x in values])
    ax.set(yticks=range(len(tokens)), yticklabels=[f"{t['index']}  {t['token']}" for t in tokens],
           xlabel="Contribution to predicted class logit", title=f"Integrated Gradients · claim {item['claim_id']}")
    ax.invert_yaxis()
    ax.axvline(0, color=NAVY, linewidth=0.8)
    return _save(fig, folder, "attribution")


def generate_figures(profile: str) -> dict[str, Path]:
    results, _ = verified_results(profile)
    folder = local("artifacts", "figures", profile)
    folder.mkdir(parents=True, exist_ok=True)
    _style()
    paths = {"architecture": architecture(folder), "dataset": _dataset(results, folder),
             "training": _training(results, folder), "retrieval": _retrieval(results, folder),
             "calibration": _calibration(results, folder)}
    paths["pubmed_confusion"] = confusion(
        results["pubmed"]["models"]["scibert_context"]["confusion"], ("BG", "OBJ", "MTH", "RES", "CON"),
        "PubMed contextual SciBERT", folder, "pubmed_confusion",
    )
    paths["scifact_confusion"] = confusion(
        results["scifact"]["verification"]["agent"]["claim_confusion"], ("NEI", "SUPPORT", "CONTRADICT"),
        "SciFact agent claim decisions", folder, "scifact_confusion",
    )
    if results["scifact"]["attributions"]:
        paths["attribution"] = _attribution(results["scifact"]["attributions"][0], folder)
    return paths
