from __future__ import annotations

from pathlib import Path
import re

import numpy as np


def _plt():
    import matplotlib.pyplot as plt

    return plt


def _sns():
    import seaborn as sns

    sns.set_theme(style="whitegrid", context="paper")
    return sns


def _savefig(path: Path) -> None:
    plt = _plt()
    path.parent.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    plt.savefig(path, dpi=180, bbox_inches="tight")
    plt.close()


def _match_colorbar_to_heatmap(ax, cbar, width_fraction: float = 0.035) -> None:
    fig = ax.figure
    fig.tight_layout()
    fig.canvas.draw()
    heatmap_pos = ax.get_position()
    cbar_pos = cbar.ax.get_position()
    cbar_width = min(cbar_pos.width, heatmap_pos.width * width_fraction)
    cbar.ax.set_position([cbar_pos.x0, heatmap_pos.y0, cbar_width, heatmap_pos.height])


def _short_condition(value: str, limit: int = 72) -> str:
    text = str(value)
    if len(text) <= limit:
        return text
    return text[: limit - 1] + "..."


def _score_column(summary):
    return "score_mean" if "score_mean" in summary.columns else "score"


def plot_score_leaderboard(condition_summary, figures_dir: Path) -> None:
    if condition_summary.empty:
        return
    plt = _plt()
    sns = _sns()
    score_col = _score_column(condition_summary)
    df = condition_summary.dropna(subset=[score_col]).copy()
    if df.empty:
        return
    df = df.sort_values(score_col, ascending=False).head(40)
    df["condition_label"] = df["condition_name"].map(_short_condition)
    plt.figure(figsize=(11, max(6, 0.22 * len(df))))
    sns.barplot(data=df, x=score_col, y="condition_label", hue="benchmark_family", dodge=False)
    plt.xlabel("Mean score")
    plt.ylabel("Condition")
    plt.title("Top Conditions by Mean Score")
    plt.legend(loc="lower right", fontsize="x-small")
    _savefig(figures_dir / "score_leaderboard.png")


def plot_core_heatmaps(condition_summary, figures_dir: Path) -> None:
    if condition_summary.empty or "benchmark_name" not in condition_summary.columns:
        return
    plt = _plt()
    sns = _sns()
    score_col = _score_column(condition_summary)
    core = condition_summary[
        condition_summary["benchmark_name"].astype(str).str.startswith("core_lever_sweep")
    ].copy()
    if core.empty:
        return
    core["condition_axis"] = (
        core["base_prompt"].astype(str)
        + " | "
        + core["action_representation_label"].astype(str)
        + "\nfailure "
        + core["failure_awareness_label"].astype(str)
        + " | scoring "
        + core["scoring_awareness_label"].astype(str)
    )
    model_order = ["qwen2:7b", "mistral:7b", "llama3.1:8b"]
    model_order = [model for model in model_order if model in set(core["controller_model_label"])]
    model_order = model_order + sorted(set(core["controller_model_label"]) - set(model_order))
    condition_order = (
        core[
            [
                "base_prompt",
                "action_representation_label",
                "failure_awareness_label",
                "scoring_awareness_label",
                "condition_axis",
            ]
        ]
        .drop_duplicates()
        .sort_values(
            [
                "base_prompt",
                "action_representation_label",
                "failure_awareness_label",
                "scoring_awareness_label",
            ]
        )["condition_axis"]
        .tolist()
    )
    for temp, temp_df in core.groupby("controller_temperature", dropna=False):
        if temp_df.empty:
            continue
        pivot = temp_df.pivot_table(
            index="condition_axis",
            columns="controller_model_label",
            values=score_col,
            aggfunc="mean",
        ).reindex(index=condition_order, columns=model_order)
        plt.figure(figsize=(14, max(5.5, 0.9 * len(pivot.index))))
        ax = sns.heatmap(
            pivot,
            cmap="viridis",
            annot=True,
            fmt=".1f",
            linewidths=0.5,
            linecolor="white",
            cbar_kws={"label": "Mean score"},
            annot_kws={"fontsize": 9},
        )
        ax.set_aspect(1.0)
        cbar = ax.collections[0].colorbar
        cbar.ax.set_ylabel("Mean score", fontsize=13)
        cbar.ax.tick_params(labelsize=11)
        plt.title(f"Core Lever Sweep Mean Score, temp={temp}", fontsize=20)
        plt.xlabel("Controller model", fontsize=13)
        plt.ylabel(
            "Prompt style | action representation | failure awareness | scoring awareness",
            fontsize=13,
        )
        plt.xticks(rotation=0, fontsize=12)
        plt.yticks(rotation=0, fontsize=12)
        temp_label = str(temp).replace(".", "p")
        _match_colorbar_to_heatmap(ax, cbar)
        path = figures_dir / f"core_lever_heatmap_temp_{temp_label}.png"
        path.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(path, dpi=180, bbox_inches="tight")
        plt.close()


def plot_temperature_delta(trials, figures_dir: Path) -> None:
    if trials.empty or "benchmark_name" not in trials.columns:
        return
    plt = _plt()
    sns = _sns()
    needed = [
        "controller_model_label",
        "base_prompt",
        "action_representation_label",
        "failure_awareness_label",
        "scoring_awareness_label",
        "root_seed",
        "controller_temperature",
        "score",
    ]
    if any(column not in trials.columns for column in needed):
        return
    core = trials[trials["benchmark_name"].astype(str).str.startswith("core_lever_sweep")].copy()
    core = core.dropna(subset=["controller_temperature", "score"])
    if core.empty or core["controller_temperature"].nunique() < 2:
        return
    group_cols = needed[:-2]
    grouped = core.groupby([*group_cols, "controller_temperature"], dropna=False)["score"].mean().reset_index()
    pivot = grouped.pivot_table(index=group_cols, columns="controller_temperature", values="score")
    if 0.0 not in pivot.columns or 0.3 not in pivot.columns:
        return
    delta = (pivot[0.3] - pivot[0.0]).reset_index(name="score_delta_0p3_minus_0p0")
    plt.figure(figsize=(8, 5))
    sns.boxplot(data=delta, x="controller_model_label", y="score_delta_0p3_minus_0p0")
    sns.stripplot(data=delta, x="controller_model_label", y="score_delta_0p3_minus_0p0", color="black", size=3)
    plt.axhline(0.0, color="0.3", linewidth=1)
    plt.xlabel("Model")
    plt.ylabel("Score delta")
    plt.title("Temperature 0.3 minus 0.0 Paired Score Delta")
    _savefig(figures_dir / "temperature_paired_delta.png")


def plot_model_sweep(condition_summary, figures_dir: Path) -> None:
    if condition_summary.empty:
        return
    plt = _plt()
    sns = _sns()
    score_col = _score_column(condition_summary)
    df = condition_summary[condition_summary["benchmark_name"].astype(str).eq("broad_model_sweep")].copy()
    if df.empty:
        return
    plt.figure(figsize=(9, 5))
    sns.barplot(data=df, x="controller_model_label", y=score_col, hue="base_prompt", errorbar=None)
    plt.xlabel("Model")
    plt.ylabel("Mean score")
    plt.title("Broad Model Sweep")
    plt.xticks(rotation=20, ha="right")
    _savefig(figures_dir / "broad_model_sweep.png")


def plot_release_sweep(condition_summary, figures_dir: Path) -> None:
    if condition_summary.empty:
        return
    plt = _plt()
    sns = _sns()
    score_col = _score_column(condition_summary)
    release = condition_summary[
        condition_summary["benchmark_family"].astype(str).eq("Release_Sweep")
    ].copy()
    release = release[release["benchmark_dir"].astype(str).str.contains("content_1.1", regex=False)]
    if release.empty:
        release = condition_summary[
            condition_summary["benchmark_family"].astype(str).eq("Release_Sweep")
        ].copy()
    if release.empty:
        return
    release = release.sort_values(score_col, ascending=False)
    plt.figure(figsize=(9, 5))
    sns.barplot(data=release, x="controller_model_label", y=score_col, errorbar=None)
    plt.xlabel("7B release/model")
    plt.ylabel("Mean score")
    plt.title("Focused 7B Release Sweep")
    plt.xticks(rotation=25, ha="right")
    _savefig(figures_dir / "focused_7b_release_sweep.png")


def plot_terminal_states(trials, figures_dir: Path) -> None:
    if trials.empty or "terminal_state" not in trials.columns:
        return
    plt = _plt()
    counts = (
        trials.groupby(["benchmark_family", "terminal_state"], dropna=False)
        .size()
        .reset_index(name="count")
    )
    if counts.empty:
        return
    totals = counts.groupby("benchmark_family")["count"].transform("sum")
    counts["fraction"] = counts["count"] / totals
    pivot = counts.pivot(index="benchmark_family", columns="terminal_state", values="fraction").fillna(0.0)
    ax = pivot.plot(kind="bar", stacked=True, figsize=(10, 5), colormap="tab20")
    ax.set_xlabel("Benchmark family")
    ax.set_ylabel("Fraction of trials")
    ax.set_title("Terminal State Composition")
    ax.legend(title="State", bbox_to_anchor=(1.02, 1), loc="upper left", fontsize="x-small")
    _savefig(figures_dir / "terminal_state_composition.png")


def plot_constant_thrust(condition_summary, figures_dir: Path) -> None:
    if condition_summary.empty or "constant_fz" not in condition_summary.columns:
        return
    plt = _plt()
    sns = _sns()
    score_col = _score_column(condition_summary)
    df = condition_summary.dropna(subset=["constant_fz", score_col]).copy()
    if df.empty:
        return
    plt.figure(figsize=(7, 4.5))
    sns.lineplot(data=df.sort_values("constant_fz"), x="constant_fz", y=score_col, marker="o")
    plt.xlabel("Constant f_z (N)")
    plt.ylabel("Mean score")
    plt.title("Constant Thrust Baseline")
    _savefig(figures_dir / "constant_thrust_baseline.png")


def plot_scatters(trials, figures_dir: Path) -> None:
    if trials.empty:
        return
    plt = _plt()
    sns = _sns()
    if {"wall_duration_seconds", "score"}.issubset(trials.columns):
        df = trials.dropna(subset=["wall_duration_seconds", "score"])
        if not df.empty:
            plt.figure(figsize=(8, 5))
            sns.scatterplot(data=df, x="wall_duration_seconds", y="score", hue="controller_model_label", alpha=0.75)
            plt.xlabel("Wall duration (s)")
            plt.ylabel("Score")
            plt.title("Runtime vs Score")
            plt.legend(fontsize="x-small")
            _savefig(figures_dir / "runtime_vs_score.png")

    if {"fz_step_variability", "score"}.issubset(trials.columns):
        df = trials.dropna(subset=["fz_step_variability", "score"])
        if not df.empty:
            plt.figure(figsize=(8, 5))
            sns.scatterplot(data=df, x="fz_step_variability", y="score", hue="controller_model_label", alpha=0.75)
            plt.xlabel("Mean absolute f_z command step change")
            plt.ylabel("Score")
            plt.title("Controller Output Variability vs Score")
            plt.legend(fontsize="x-small")
            _savefig(figures_dir / "variability_vs_score.png")

    if {"urgent_fz_increase_rate", "score"}.issubset(trials.columns):
        df = trials.dropna(subset=["urgent_fz_increase_rate", "score"])
        if not df.empty:
            plt.figure(figsize=(8, 5))
            sns.scatterplot(data=df, x="urgent_fz_increase_rate", y="score", hue="controller_model_label", alpha=0.75)
            plt.xlabel("Urgent-climb thrust increase rate")
            plt.ylabel("Score")
            plt.title("Altitude Rescue Response vs Score")
            plt.legend(fontsize="x-small")
            _savefig(figures_dir / "rescue_response_vs_score.png")


def plot_aggregate_traces(trace_rows, trials, figures_dir: Path) -> None:
    if trace_rows.empty or trials.empty:
        return
    plt = _plt()
    sns = _sns()
    score_col = "score"
    top_conditions = (
        trials.dropna(subset=[score_col])
        .groupby("condition_name", dropna=False)[score_col]
        .mean()
        .sort_values(ascending=False)
        .head(6)
        .index
    )
    df = trace_rows[trace_rows["condition_name"].isin(top_conditions)].copy()
    if df.empty:
        return
    variables = [
        ("altitude_error", "Altitude error (m)"),
        ("v_z_world", "World vertical velocity (m/s)"),
        ("f_z_cmd", "Commanded f_z (N)"),
    ]
    for variable, label in variables:
        if variable not in df.columns:
            continue
        plt.figure(figsize=(10, 5))
        sns.lineplot(
            data=df,
            x="time",
            y=variable,
            hue="condition_name",
            estimator="median",
            errorbar=("pi", 50),
            legend=False,
        )
        plt.xlabel("Time (s)")
        plt.ylabel(label)
        plt.title(f"Aggregate Trace: {label}")
        _savefig(figures_dir / f"aggregate_trace_{variable}.png")


def plot_representative_traces(trace_rows, trials, figures_dir: Path) -> None:
    if trace_rows.empty or trials.empty or "trial_id" not in trace_rows.columns:
        return
    plt = _plt()
    if "score" not in trials.columns:
        return
    score_df = trials.dropna(subset=["score"]).copy()
    if score_df.empty:
        return
    mean_score = float(score_df["score"].mean())
    representatives = {
        "best": score_df.sort_values("score", ascending=False).iloc[0],
        "worst": score_df.sort_values("score", ascending=True).iloc[0],
        "typical": score_df.iloc[(score_df["score"] - mean_score).abs().argsort().iloc[0]],
    }
    for label, row in representatives.items():
        trial_id = row["trial_id"]
        df = trace_rows[trace_rows["trial_id"].eq(trial_id)].copy()
        if df.empty:
            continue
        fig, axes = plt.subplots(4, 1, figsize=(10, 8), sharex=True)
        axes[0].plot(df["time"], df["p_z"], label="p_z")
        axes[0].plot(df["time"], df["target_z"], label="target_z", linestyle="--")
        axes[0].set_ylabel("z (m)")
        axes[0].legend(fontsize="x-small")
        axes[1].plot(df["time"], df["v_z_world"], color="tab:orange")
        axes[1].set_ylabel("v_z world")
        axes[2].plot(df["time"], df["tilt_abs"], color="tab:green")
        axes[2].set_ylabel("tilt")
        axes[3].plot(df["time"], df["f_z_cmd"], color="tab:red")
        axes[3].axhline(5.0, color="0.4", linewidth=1, linestyle="--")
        axes[3].set_ylabel("f_z cmd")
        axes[3].set_xlabel("Time (s)")
        fig.suptitle(
            f"{label.title()} Trial: {trial_id} | score={row['score']:.3f} | {row.get('terminal_state', '')}",
        )
        _savefig(figures_dir / f"representative_trace_{label}.png")


def generate_all_figures(trials, condition_summary, trace_rows, output_root: Path) -> None:
    figures_dir = output_root / "figures"
    plot_score_leaderboard(condition_summary, figures_dir)
    plot_core_heatmaps(condition_summary, figures_dir)
    plot_temperature_delta(trials, figures_dir)
    plot_model_sweep(condition_summary, figures_dir)
    plot_release_sweep(condition_summary, figures_dir)
    plot_terminal_states(trials, figures_dir)
    plot_constant_thrust(condition_summary, figures_dir)
    plot_scatters(trials, figures_dir)
    plot_aggregate_traces(trace_rows, trials, figures_dir)
    plot_representative_traces(trace_rows, trials, figures_dir)
