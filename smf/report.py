"""One scorecard format for every model: smf-report-1.

Each model's evaluation writes its own report in its own shape. Nothing here changes those. An adapter per
shape reads a model's report and returns the same summary, so models can be read side by side:

    schema            "smf-report-1"
    model, label, version (the registry's beta, when there is one), generated_at, advisory_only
    dataset           {sha256, rows} - either may be null
    headline          {name, value, higher_is_better, baseline, baseline_value} - the one number to look at
                      first, next to the best baseline scored on the same rows; null when the report has none
    metrics           [{name, value, higher_is_better}] on held-out data
    baselines         [{name, metrics: [...]}] on the same rows
    gates             [{name, status: pass | fail | deferred, detail}]
    overall_pass      the report's own verdict; null when it gives none (never inferred here)
    independent_test  {name, metrics, baselines} on data from another source, or null
    source_report     the file it was read from; adapter - which adapter read it

The summary is computed from the model's report whenever it is asked for (a JSON read), so it cannot go stale
and nothing has to remember to write it. Asking also records the run in the model's history
(pipelines/experiment_log.py) the first time a new report is seen.

Adapters are chosen by `report_adapter` on the model's entry in pipeline/registry.py:
    gates        {gates: [{name, status, ...}], overall_pass, scores: {...}}       risk fusion, fire weather, ensemble, outlook
    checks       {checks: {name: bool}, pass, metrics: {candidate: {...}, incumbent_control: {...}, ...}}   station lines
    fire_escape  {targets: {escape_10ac: {holdout: {model: {...}, monthly_rate: {...}, ...}}}}
"""
from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Dict, List, Optional

SCHEMA = "smf-report-1"
GATE_STATUS = {"pass": "pass", "passed": "pass", "fail": "fail", "failed": "fail"}     # anything else is "deferred"
SCALARS = (int, float)


def _metric(name: str, value, higher_is_better: Optional[bool] = None) -> dict:
    return {"name": name, "value": float(value), "higher_is_better": higher_is_better}


def _numbers(mapping: dict, higher: Dict[str, bool]) -> List[dict]:
    return [_metric(name, value, higher.get(name)) for name, value in (mapping or {}).items()
            if isinstance(value, SCALARS) and not isinstance(value, bool)]


def _headline(name: str, value, higher_is_better: bool, baselines: Dict[str, float]) -> dict:
    """The model's number beside the best baseline (the hardest one to beat) on the same rows."""
    best = None
    if baselines:
        best = (max if higher_is_better else min)(baselines.items(), key=lambda item: item[1])
    return {"name": name, "value": float(value), "higher_is_better": higher_is_better,
            "baseline": best[0] if best else None, "baseline_value": float(best[1]) if best else None}


def beats_baseline(headline: Optional[dict]) -> Optional[bool]:
    if not headline or headline.get("baseline_value") is None:
        return None
    if headline["higher_is_better"]:
        return headline["value"] > headline["baseline_value"]
    return headline["value"] < headline["baseline_value"]


# --- adapters: native report dict -> the model-specific half of the summary -------------------------------

def from_gates(report: dict, report_path: Path) -> dict:
    gates = []
    for gate in report.get("gates") or []:
        detail = ", ".join(f"{key}={value:.4g}" if isinstance(value, float) else f"{key}={value}"
                           for key, value in gate.items() if key not in ("name", "status") and isinstance(value, (int, float, str, bool)))
        gates.append({"name": gate.get("name", "?"), "status": GATE_STATUS.get(str(gate.get("status")).lower(), "deferred"),
                      "detail": detail})
    scores = report.get("scores") or {}
    numeric = {name: value for name, value in scores.items() if isinstance(value, SCALARS) and not isinstance(value, bool)}
    headline, baselines = None, []
    if "candidate" in numeric:
        # One score per model on the same rows, lower is better (a loss): the others are the baselines.
        others = {name: value for name, value in numeric.items() if name != "candidate"}
        headline = _headline("score (lower is better)", numeric["candidate"], False, others)
        metrics = [_metric("score", numeric["candidate"], False)]
        baselines = [{"name": name, "metrics": [_metric("score", value, False)]} for name, value in others.items()]
    else:
        higher = {name: ("r2" in name or "auc" in name or "skill" in name) for name in numeric}
        metrics = [_metric(name, value, higher[name] if any(k in name for k in ("r2", "auc", "skill", "mae", "rmse", "brier")) else None)
                   for name, value in numeric.items()]
    overall = report.get("overall_pass")
    return {"dataset": {"sha256": report.get("split_sha256") or report.get("dataset_sha256"), "rows": report.get("row_count")},
            "headline": headline, "metrics": metrics, "baselines": baselines, "gates": gates,
            "overall_pass": overall if isinstance(overall, bool) else None, "independent_test": None,
            "advisory_only": bool(report.get("advisory_only", False))}


def from_checks(report: dict, report_path: Path) -> dict:
    higher = {"mae": False, "rmse": False, "bias": None, "r2": True}
    keep = ("mae", "rmse", "bias", "r2")
    groups = report.get("metrics") or {}
    def scalars(group):
        return [_metric(name, group[name], higher[name]) for name in keep if isinstance(group.get(name), SCALARS)]
    candidate = groups.get("candidate") or {}
    baselines = [{"name": name, "metrics": scalars(group)} for name, group in groups.items()
                 if name != "candidate" and isinstance(group, dict) and scalars(group)]
    headline = None
    if isinstance(candidate.get("mae"), SCALARS):
        headline = _headline("MAE", candidate["mae"], False,
                             {name: group["mae"] for name, group in groups.items()
                              if name != "candidate" and isinstance(group, dict) and isinstance(group.get("mae"), SCALARS)})
    verdict = report.get("pass")
    return {"dataset": {"sha256": report.get("dataset_sha256"), "rows": report.get("samples")},
            "headline": headline, "metrics": scalars(candidate), "baselines": baselines,
            "gates": [{"name": name, "status": "pass" if passed else "fail", "detail": ""} for name, passed in (report.get("checks") or {}).items()],
            "overall_pass": verdict if isinstance(verdict, bool) else None, "independent_test": None,
            "advisory_only": bool(report.get("prospective_shadow_required", False))}


def from_fire_escape(report: dict, report_path: Path) -> dict:
    """The 10-acre target leads. Held-out years for the headline; the year-block cross-validation alongside."""
    targets = report.get("targets") or {}
    metrics, baselines, headline = [], {}, None
    for target, body in targets.items():
        holdout, crossval = body.get("holdout") or {}, body.get("cross_validation") or {}
        for view, rows in (("held-out years", holdout), ("cross-validation", crossval)):
            model = rows.get("model") or {}
            if "auc" in model:
                metrics.append(_metric(f"{target} AUC, {view}", model["auc"], True))
            if "brier_skill" in model:
                metrics.append(_metric(f"{target} Brier skill, {view}", model["brier_skill"], True))
        for name, row in holdout.items():
            if name not in ("model", "model_weather_only") and isinstance(row, dict) and "auc" in row:
                baselines.setdefault(name, []).append(_metric(f"{target} AUC, held-out years", row["auc"], True))
    first = next(iter(targets), None)
    if first and "auc" in (targets[first].get("holdout") or {}).get("model", {}):
        holdout = targets[first]["holdout"]
        headline = _headline(f"{first} AUC, held-out years", holdout["model"]["auc"], True,
                             {name: row["auc"] for name, row in holdout.items()
                              if name not in ("model", "model_weather_only") and isinstance(row, dict) and "auc" in row})
    independent = None
    neris = report_path.with_name(report_path.name.replace("_evaluation.json", "_neris_test.json"))
    if neris.is_file():                                  # fire-department records the model never saw (county_test.py)
        outcomes = json.loads(neris.read_text(encoding="utf-8")).get("outcomes") or {}
        rows = outcomes.get("neris_acres_10") or {}
        model = rows.get("model:escape_10ac") or {}
        if model.get("auc") is not None:
            independent = {"name": "NERIS fire-department records, 2026: a reported fire of 10+ acres",
                           "metrics": [_metric("AUC", model["auc"], True)],
                           "baselines": [{"name": name, "metrics": [_metric("AUC", row["auc"], True)]}
                                         for name, row in rows.items() if not name.startswith("model:") and row.get("auc") is not None]}
    dataset = report.get("dataset") or {}
    return {"dataset": {"sha256": dataset.get("sha256"), "rows": dataset.get("fires")}, "headline": headline, "metrics": metrics,
            "baselines": [{"name": name, "metrics": rows} for name, rows in baselines.items()], "gates": [],
            "overall_pass": None, "independent_test": independent, "advisory_only": True, "version": report.get("version")}


def from_nexgen(report: dict, report_path: Path) -> dict:
    frozen = report["historical_frozen"]
    recall = frozen["Elevated"]["v3_review"]["recall"]
    previous_recall = frozen["Elevated"]["v2_review"]["recall"]
    headline = (_headline("Historical frozen Elevated+ recall", recall, True,
                          {"V2": previous_recall} if previous_recall is not None else {})
                if recall is not None else None)

    def metrics(row, review):
        result = []
        for tier in ("Elevated", "Critical", "Extreme"):
            for name in ("recall", "precision", "critical_success_index", "false_alarms"):
                value = row[tier][review].get(name)
                if value is not None:
                    result.append(_metric(f"{tier}+ {name}", value, name != "false_alarms"))
        return result

    return {"dataset": {"sha256": None, "rows": frozen["rows"]},
            "headline": headline,
            "metrics": metrics(frozen, "v3_review"), "baselines": [{"name": "V2", "metrics": metrics(frozen, "v2_review")}],
            "gates": [{"name": "Prospective severe-event validation", "status": "deferred", "detail": "Extreme validation remains insufficient."},
                      {"name": "Statewide spatial validation", "status": "deferred", "detail": "The grid transfer requires independent verification."}],
            "overall_pass": None, "advisory_only": True,
            "independent_test": {"name": "Modern forward station archive", "metrics": metrics(report["modern_forward"], "v3_review"),
                                 "baselines": [{"name": "V2", "metrics": metrics(report["modern_forward"], "v2_review")}]}}


ADAPTERS: Dict[str, Callable[[dict, Path], dict]] = {"gates": from_gates, "checks": from_checks, "fire_escape": from_fire_escape,
                                                  "nexgen": from_nexgen}


# --- summaries --------------------------------------------------------------------------------------------

def _registered_version(model_type: str) -> Optional[str]:
    try:
        from models.versioning import get_model_entry
        beta = get_model_entry(model_type).get("beta")
        return beta.get("version") if beta else None
    except Exception:                                    # no registry on this machine yet
        return None


def summarize(target) -> Optional[dict]:
    """The smf-report-1 summary of a registry target's latest report; None when it has no adapter or no report yet."""
    adapter = ADAPTERS.get(target.report_adapter)
    path = target.report_path
    if target.report_adapter == "nexgen":
        from models.versioning import get_model_entry, API_DIR
        evaluation = (get_model_entry(target.model_type).get("beta") or {}).get("assets", {}).get("evaluation")
        if evaluation:
            path = API_DIR / evaluation["file"]
    if adapter is None or path is None or not Path(path).is_file():
        return None
    path = Path(path)
    report = json.loads(path.read_text(encoding="utf-8"))
    body = adapter(report, path)
    generated = report.get("generated_at") or datetime.fromtimestamp(path.stat().st_mtime, timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    return {"schema": SCHEMA, "model": target.model_type, "label": target.label,
            "version": body.pop("version", None) or _registered_version(target.model_type), "generated_at": generated,
            **body, "source_report": str(path), "adapter": target.report_adapter}


def record_run(summary: dict) -> bool:
    """Append this report to the model's run history, once. True when a row was added."""
    from pipelines.experiment_log import append_experiment, read_experiments

    seen = {(row.get("params") or {}).get("report_generated_at") for row in read_experiments(summary["model"])}
    if summary["generated_at"] in seen:
        return False
    headline = summary.get("headline") or {}
    metrics = {"overall_pass": summary["overall_pass"]}
    if headline:
        metrics.update({headline["name"]: headline["value"], "best_baseline": headline.get("baseline"),
                        "best_baseline_value": headline.get("baseline_value")})
    append_experiment(summary["model"], metrics, beta_version=summary.get("version"),
                      params={"report_generated_at": summary["generated_at"], "schema": SCHEMA})
    return True


def all_summaries(record: bool = True) -> List[dict]:
    """Every registered model's summary (those that have a report), newest report first."""
    from pipeline.registry import TRAIN_TARGETS

    out = []
    for target in TRAIN_TARGETS:
        try:
            summary = summarize(target)
        except (OSError, ValueError, KeyError, TypeError) as error:    # one unreadable report must not hide the others
            summary = None
            print(f"smf report: could not read {target.model_type}'s report ({error})")
        if summary is not None:
            if record:
                record_run(summary)
            out.append(summary)
    return sorted(out, key=lambda summary: summary["generated_at"], reverse=True)


# --- printing ---------------------------------------------------------------------------------------------

def _gate_counts(gates: List[dict]) -> str:
    if not gates:
        return "no gates"
    counts = {status: sum(1 for gate in gates if gate["status"] == status) for status in ("pass", "fail", "deferred")}
    return ", ".join(f"{count} {status}" for status, count in counts.items() if count)


def verdict(summary: dict) -> str:
    if summary["overall_pass"] is True:
        return "PASS"
    if summary["overall_pass"] is False:
        return "FAIL"
    return "no verdict"


def headline_text(summary: dict) -> str:
    headline = summary.get("headline")
    if not headline:
        return "-"
    text = f"{headline['name']} {headline['value']:.4g}"
    if headline.get("baseline_value") is not None:
        better = beats_baseline(headline)
        text += f" vs {headline['baseline']} {headline['baseline_value']:.4g} ({'better' if better else 'NOT better'})"
    return text


def print_table(summaries: List[dict]) -> None:
    if not summaries:
        print("No reports yet. Run a model's evaluate stage first: smf run <model> --stage evaluate")
        return
    width = max(len(summary["model"]) for summary in summaries)
    for summary in summaries:
        print(f"{summary['model']:{width}}  {verdict(summary):10}  {summary['generated_at'][:10]}  {headline_text(summary)}")
        print(f"{'':{width}}  gates: {_gate_counts(summary['gates'])}")


def print_one(summary: dict) -> None:
    print(f"{summary['label']}  ({summary['model']}" + (f", {summary['version']}" if summary.get("version") else "") + ")")
    print(f"  report {summary['generated_at']}  |  verdict: {verdict(summary)}" + ("  |  advisory only" if summary["advisory_only"] else ""))
    print(f"  headline: {headline_text(summary)}")
    if summary["metrics"]:
        print("  held-out metrics:")
        for metric in summary["metrics"]:
            print(f"    {metric['name']}: {metric['value']:.4g}")
    for baseline in summary["baselines"]:
        print(f"  baseline {baseline['name']}: " + ", ".join(f"{m['name']} {m['value']:.4g}" for m in baseline["metrics"]))
    if summary["gates"]:
        print(f"  gates ({_gate_counts(summary['gates'])}):")
        for gate in summary["gates"]:
            print(f"    [{gate['status']:8}] {gate['name']}" + (f"  ({gate['detail']})" if gate["detail"] else ""))
    test = summary.get("independent_test")
    if test:
        print(f"  independent test - {test['name']}:")
        print("    model: " + ", ".join(f"{m['name']} {m['value']:.4g}" for m in test["metrics"]))
        for baseline in test.get("baselines", []):
            print(f"    {baseline['name']}: " + ", ".join(f"{m['name']} {m['value']:.4g}" for m in baseline["metrics"]))
    print(f"  from {summary['source_report']}")
