import json

import numpy as np
from dash import dcc, html

from src.evaluation import evaluate_all


def test_latency_uses_empirical_percentile(monkeypatch):
    ticks = iter([0, 1000000, 2000000, 4000000, 5000000, 105000000])
    monkeypatch.setattr(evaluate_all.time, "perf_counter_ns", lambda: next(ticks))
    calls = []
    result = evaluate_all.measure_latency(calls.append, [1, 2], repeats=3)
    assert result == {"batch_size": 2, "repeats": 3, "p95_ms": np.percentile([1, 2, 100], 95)}
    assert len(calls) == 4


def test_dashboard_matches_saved_evaluation(review_dashboard, review_report):
    ui = review_dashboard
    assert ui.evaluation_report() == review_report
    chart = ui.render_tab("calibration-tab")
    rows = {
        row.children[0].children: [cell.children for cell in row.children[1:]]
        for row in chart._traverse() if isinstance(row, html.Tr) and isinstance(row.children[0], html.Td)
    }
    for key, label in (("auroc", "AUROC"), ("ece", "ECE"), ("brier_score", "Brier")):
        assert rows[label] == [
            f"{review_report['multimodal_calibrated'][method][key]:.4f}" for method in ("isotonic", "platt")
        ]
    graph = next(node for node in chart._traverse() if isinstance(node, dcc.Graph))
    traces = {trace.name: trace for trace in graph.figure.data}
    for method, bins in review_report["reliability_bins"].items():
        trace = traces[method.title()]
        assert list(trace.x) == [b["predicted"] for b in bins]
        assert list(trace.y) == [b["observed"] for b in bins]
        assert sum(b["count"] for b in bins) == review_report["test_rows"]

    fairness = ui.render_tab("fairness-tab")
    assert "blocked pending original prepared labels" in str(fairness)
    table = next(node for node in fairness._traverse() if isinstance(node, html.Tbody))
    assert [[cell.children for cell in row.children] for row in table.children] == [
        [label, *(str(review_report["fairness"][key][method]["equalized_odds_gap"])
                  for method in ("baseline", "isotonic"))]
        for key, label in (("sex_label", "Sex"), ("age_subgroup", "Age"), ("edu_subgroup", "Education"))
    ]
    review_report["fairness"]["sex_label"]["baseline"]["equalized_odds_gap"] = None
    ui.REPORT_PATH.write_text(json.dumps(review_report), encoding="utf-8")
    assert "Unavailable" in str(ui.render_tab("fairness-tab"))

    ui.REPORT_PATH.unlink()
    assert ui.evaluation_report() == {}
    missing = ui.render_tab("calibration-tab")
    graph = next(node for node in missing._traverse() if isinstance(node, dcc.Graph))
    assert graph.figure.layout.title.text == "Historical report unavailable"
    assert [trace.name for trace in graph.figure.data] == ["Perfect calibration"]
    assert all(cell.children == "N/A" for row in missing._traverse()
               if isinstance(row, html.Tr) and isinstance(row.children[0], html.Td)
               for cell in row.children[1:])
    assert "Historical fairness metrics unavailable" in str(ui.render_tab("fairness-tab"))
