# Written by Vince Michael Javier Samson
# SID - 696742

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import pearsonr, spearmanr


df = pd.read_csv("private_dataset.csv")

persons = ["Ethan", "Japo", "Noel", "Rajan", "Vince", "Allen"]
order = [p for p in persons if p in df["person_id"].unique()]

features = ["sleep_duration", "caffeine_intake", "physical_activity", "screen_time"]

sns.set_theme(style="whitegrid")
palette = dict(zip(order, sns.color_palette("Set2", len(order))))

for feat in features:
    fig, ax = plt.subplots(figsize=(10, 6))

    sns.scatterplot(
        data=df, x=feat, y="sleep_quality", hue="person_id",
        hue_order=order, palette=palette, s=90, alpha=0.85,
        edgecolor="white", ax=ax, legend="full",
    )

    sns.regplot(
        data=df, x=feat, y="sleep_quality",
        scatter=False, color="black", line_kws={"lw": 2, "ls": "--"},
        ax=ax, label="Overall trend",
    )

    for p in order:
        sub = df[df["person_id"] == p]
        if len(sub) >= 3:
            sns.regplot(
                data=sub, x=feat, y="sleep_quality",
                scatter=False, color=palette[p], line_kws={"lw": 1, "alpha": 0.6},
                ax=ax,
            )

    r_all, _ = pearsonr(df[feat], df["sleep_quality"])
    rho_all, _ = spearmanr(df[feat], df["sleep_quality"])
    ax.text(
        0.02, 0.97,
        f"Overall Pearson r = {r_all:+.2f}\nOverall Spearman ρ = {rho_all:+.2f}",
        transform=ax.transAxes, va="top", fontsize=10,
        bbox=dict(boxstyle="round", fc="white", ec="gray", alpha=0.8),
    )

    ax.set_title(f"sleep_quality vs {feat}  (by person_id)",
                 fontsize=13, weight="bold")
    ax.set_xlabel(feat)
    ax.set_ylabel("sleep_quality")
    ax.legend(title="person_id", bbox_to_anchor=(1.02, 1), loc="upper left")
    plt.tight_layout()
    plt.savefig(f"corr_{feat}_vs_sleep_quality.png", dpi=150, bbox_inches="tight")
    plt.show()

fig, axes = plt.subplots(2, 2, figsize=(16, 12))
axes = axes.flatten()

for i, feat in enumerate(features):
    ax = axes[i]
    sns.scatterplot(
        data=df, x=feat, y="sleep_quality", hue="person_id",
        hue_order=order, palette=palette, s=70, alpha=0.85,
        edgecolor="white", ax=ax, legend=(i == 0),
    )
    sns.regplot(
        data=df, x=feat, y="sleep_quality",
        scatter=False, color="black", line_kws={"lw": 2, "ls": "--"}, ax=ax,
    )
    r_all, _ = pearsonr(df[feat], df["sleep_quality"])
    ax.set_title(f"{feat} vs sleep_quality  (r = {r_all:+.2f})",
                 fontsize=12, weight="bold")
    ax.set_xlabel(feat)
    ax.set_ylabel("sleep_quality")

plt.suptitle("sleep_quality vs each variable — colored by person_id",
             fontsize=15, weight="bold")
plt.tight_layout()
plt.savefig("corr_all_vs_sleep_quality.png", dpi=150, bbox_inches="tight")
plt.show()

rows = []
for feat in features:
    r_all, p_all = pearsonr(df[feat], df["sleep_quality"])
    rho_all, sp_all = spearmanr(df[feat], df["sleep_quality"])
    row = {"feature": feat, "scope": "ALL",
           "pearson_r": round(r_all, 3), "pearson_p": round(p_all, 4),
           "spearman_rho": round(rho_all, 3), "spearman_p": round(sp_all, 4)}
    rows.append(row)
    for p in order:
        sub = df[df["person_id"] == p]
        if len(sub) >= 3:
            r, pv = pearsonr(sub[feat], sub["sleep_quality"])
            rho, sp = spearmanr(sub[feat], sub["sleep_quality"])
            rows.append({
                "feature": feat, "scope": p,
                "pearson_r": round(r, 3), "pearson_p": round(pv, 4),
                "spearman_rho": round(rho, 3), "spearman_p": round(sp, 4),
            })

corr_df = pd.DataFrame(rows)
corr_df.to_csv("sleep_quality_correlations.csv", index=False)
print(corr_df.to_string(index=False))

# Heat map
pivot = corr_df[corr_df["scope"] != "ALL"].pivot(
    index="scope", columns="feature", values="pearson_r"
).reindex(order)

plt.figure(figsize=(8, 5))
sns.heatmap(pivot, annot=True, fmt="+.2f", cmap="RdBu_r",
            center=0, vmin=-1, vmax=1, linewidths=0.5)
plt.title("Per-person Pearson r: feature vs sleep_quality", weight="bold")
plt.xlabel("feature")
plt.ylabel("person_id")
plt.tight_layout()
plt.savefig("corr_heatmap_by_person.png", dpi=150, bbox_inches="tight")
plt.show()

print("\nSaved files:")
print(" - corr_<feature>_vs_sleep_quality.png  (one per feature)")
print(" - corr_all_vs_sleep_quality.png")
print(" - corr_heatmap_by_person.png")
print(" - sleep_quality_correlations.csv")
