from __future__ import annotations

from importlib import import_module


_EXPORTS = {
    "ActionRepresentation": "project.benchmarking.spec",
    "BenchmarkAggregationResult": "project.benchmarking.aggregation",
    "BenchmarkAggregator": "project.benchmarking.aggregation",
    "BenchmarkMetricsResult": "project.benchmarking.metrics",
    "BenchmarkRunManifest": "project.benchmarking.runner",
    "BenchmarkRunResult": "project.benchmarking.runner",
    "BenchmarkRunner": "project.benchmarking.runner",
    "BenchmarkSpec": "project.benchmarking.spec",
    "BenchmarkSuiteCase": "project.benchmarking.suite",
    "BenchmarkSuiteCaseResult": "project.benchmarking.suite",
    "BenchmarkSuiteResult": "project.benchmarking.suite",
    "BenchmarkSuiteRunner": "project.benchmarking.suite",
    "BenchmarkSummaryRow": "project.benchmarking.aggregation",
    "CacheSize": "project.benchmarking.spec",
    "ConditionSpec": "project.benchmarking.spec",
    "ControllerKnobs": "project.benchmarking.spec",
    "ExampleSelectionStrategy": "project.benchmarking.spec",
    "FailureAwareness": "project.benchmarking.spec",
    "LLMGenerationConfig": "project.benchmarking.config",
    "MetricExtractor": "project.benchmarking.metrics",
    "MissionSpec": "project.benchmarking.spec",
    "NumericSummary": "project.benchmarking.aggregation",
    "ObjectiveFraming": "project.benchmarking.spec",
    "PromptEvolutionKnobs": "project.benchmarking.spec",
    "RewriteAggressiveness": "project.benchmarking.spec",
    "RuntimeConfig": "project.benchmarking.config",
    "RuntimeSeeds": "project.benchmarking.config",
    "ScoringAwareness": "project.benchmarking.spec",
    "StateRepresentation": "project.benchmarking.spec",
    "TemporalContext": "project.benchmarking.spec",
    "TrialExecutionRecord": "project.benchmarking.runner",
    "TrialMetrics": "project.benchmarking.metrics",
    "TrialSpec": "project.benchmarking.spec",
    "default_controller_llm_config": "project.benchmarking.config",
    "default_prompt_designer_llm_config": "project.benchmarking.config",
    "make_llm_smoke_spec": "project.benchmarking.presets",
    "make_llm_systematic_specs": "project.benchmarking.presets",
    "make_lqr_smoke_spec": "project.benchmarking.presets",
    "run_and_summarize_benchmark": "project.benchmarking.workflow",
}

__all__ = sorted(_EXPORTS)


def __getattr__(name: str):
    if name not in _EXPORTS:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

    module = import_module(_EXPORTS[name])
    value = getattr(module, name)
    globals()[name] = value
    return value
