"""HTML reporter with interactive charts."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from jinja2 import Environment, FileSystemLoader, select_autoescape

from rag_eval.core.runner import EvaluationResult
from rag_eval.reporters.base import BaseReporter
from rag_eval.utils.logging import get_logger

logger = get_logger(__name__)


HTML_TEMPLATE = """
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>RAG Evaluation Report - {{ run_id }}</title>
    <script src="https://cdn.jsdelivr.net/npm/chart.js@4.4.1/dist/chart.umd.min.js"></script>
    <style>
        * { box-sizing: border-box; margin: 0; padding: 0; }
        body { font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif; background: #0d1117; color: #c9d1d9; line-height: 1.6; padding: 20px; }
        .container { max-width: 1200px; margin: 0 auto; }
        header { border-bottom: 1px solid #30363d; padding-bottom: 20px; margin-bottom: 30px; }
        h1 { font-size: 2.5rem; background: linear-gradient(90deg, #36BCF7, #8b5cf6); -webkit-background-clip: text; -webkit-text-fill-color: transparent; }
        .subtitle { color: #8b949e; margin-top: 8px; }
        .grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(300px, 1fr)); gap: 20px; margin-bottom: 30px; }
        .card { background: #161b22; border: 1px solid #30363d; border-radius: 8px; padding: 20px; }
        .card h3 { font-size: 1.1rem; color: #8b949e; margin-bottom: 16px; text-transform: uppercase; letter-spacing: 0.5px; }
        .metric { display: flex; justify-content: space-between; padding: 8px 0; border-bottom: 1px solid #21262d; }
        .metric:last-child { border-bottom: none; }
        .metric-label { color: #8b949e; }
        .metric-value { font-weight: 600; color: #36BCF7; }
        .chart-container { height: 300px; margin-top: 16px; }
        .section { margin-bottom: 30px; }
        .section h2 { font-size: 1.5rem; margin-bottom: 16px; color: #e6edf3; }
        table { width: 100%; border-collapse: collapse; }
        th, td { padding: 12px; text-align: left; border-bottom: 1px solid #21262d; }
        th { color: #8b949e; font-weight: 600; }
        tr:hover { background: #161b22; }
        .badge { display: inline-block; padding: 2px 8px; border-radius: 4px; font-size: 0.75rem; font-weight: 600; }
        .badge-success { background: #238636; color: #fff; }
        .badge-warning { background: #9e6a03; color: #fff; }
        .badge-danger { background: #da3633; color: #fff; }
        .progress-bar { height: 8px; background: #21262d; border-radius: 4px; overflow: hidden; }
        .progress-fill { height: 100%; background: linear-gradient(90deg, #36BCF7, #8b5cf6); border-radius: 4px; }
        footer { margin-top: 40px; padding-top: 20px; border-top: 1px solid #30363d; color: #8b949e; text-align: center; }
    </style>
</head>
<body>
    <div class="container">
        <header>
            <h1>RAG Evaluation Report</h1>
            <p class="subtitle">Run ID: {{ run_id }} | Retriever: {{ retriever }} | {{ num_queries }} queries</p>
        </header>

        <div class="grid">
            <div class="card">
                <h3>Retrieval Metrics</h3>
                {% for key, value in retrieval_metrics.items() %}
                <div class="metric">
                    <span class="metric-label">{{ key }}</span>
                    <span class="metric-value">{{ "%.4f"|format(value) if value is number else value }}</span>
                </div>
                {% endfor %}
            </div>

            <div class="card">
                <h3>System Metrics</h3>
                {% for key, value in system_metrics.items() %}
                <div class="metric">
                    <span class="metric-label">{{ key }}</span>
                    <span class="metric-value">{{ "%.2f"|format(value) if value is number else value }}</span>
                </div>
                {% endfor %}
            </div>

            <div class="card">
                <h3>Configuration</h3>
                <div class="metric"><span class="metric-label">Top-K</span><span class="metric-value">{{ config.top_k }}</span></div>
                <div class="metric"><span class="metric-label">Dataset</span><span class="metric-value">{{ config.dataset }}</span></div>
                <div class="metric"><span class="metric-label">Batch Size</span><span class="metric-value">{{ config.batch_size }}</span></div>
            </div>
        </div>

        <div class="section">
            <h2>📊 Metric Visualization</h2>
            <div class="grid">
                <div class="card">
                    <h3>Recall@K</h3>
                    <canvas id="recallChart" class="chart-container"></canvas>
                </div>
                <div class="card">
                    <h3>Precision@K</h3>
                    <canvas id="precisionChart" class="chart-container"></canvas>
                </div>
                <div class="card">
                    <h3>NDCG@K</h3>
                    <canvas id="ndcgChart" class="chart-container"></canvas>
                </div>
            </div>
        </div>

        <div class="section">
            <h2>📋 Query Results</h2>
            <div class="card" style="overflow-x: auto;">
                <table>
                    <thead>
                        <tr>
                            <th>#</th>
                            <th>Query</th>
                            <th>Results</th>
                            <th>Latency (ms)</th>
                            <th>Top Score</th>
                        </tr>
                    </thead>
                    <tbody>
                        {% for r in query_results %}
                        <tr>
                            <td>{{ loop.index }}</td>
                            <td>{{ r.query[:100] }}{% if r.query|length > 100 %}...{% endif %}</td>
                            <td>{{ r.num_results }}</td>
                            <td>{{ "%.1f"|format(r.latency_ms) }}</td>
                            <td>{{ "%.4f"|format(r.results[0].score) if r.results else "N/A" }}</td>
                        </tr>
                        {% endfor %}
                    </tbody>
                </table>
            </div>
        </div>

        <footer>
            Generated by <a href="https://github.com/oblackx/rag-eval-toolkit" style="color: #36BCF7;">RAG Eval Toolkit</a>
        </footer>
    </div>

    <script>
        // Recall@K Chart
        const recallData = {{ recall_chart_data|tojson }};
        new Chart(document.getElementById('recallChart'), {
            type: 'bar',
            data: {
                labels: recallData.labels,
                datasets: [{
                    label: 'Recall@K',
                    data: recallData.values,
                    backgroundColor: 'rgba(54, 188, 247, 0.8)',
                    borderColor: '#36BCF7',
                    borderWidth: 1
                }]
            },
            options: { responsive: true, maintainAspectRatio: false, plugins: { legend: { display: false } } }
        });

        // Precision@K Chart
        const precisionData = {{ precision_chart_data|tojson }};
        new Chart(document.getElementById('precisionChart'), {
            type: 'bar',
            data: {
                labels: precisionData.labels,
                datasets: [{
                    label: 'Precision@K',
                    data: precisionData.values,
                    backgroundColor: 'rgba(139, 92, 246, 0.8)',
                    borderColor: '#8b5cf6',
                    borderWidth: 1
                }]
            },
            options: { responsive: true, maintainAspectRatio: false, plugins: { legend: { display: false } } }
        });

        // NDCG@K Chart
        const ndcgData = {{ ndcg_chart_data|tojson }};
        new Chart(document.getElementById('ndcgChart'), {
            type: 'bar',
            data: {
                labels: ndcgData.labels,
                datasets: [{
                    label: 'NDCG@K',
                    data: ndcgData.values,
                    backgroundColor: 'rgba(35, 134, 54, 0.8)',
                    borderColor: '#238636',
                    borderWidth: 1
                }]
            },
            options: { responsive: true, maintainAspectRatio: false, plugins: { legend: { display: false } } }
        });
    </script>
</body>
</html>
"""


class HTMLReporter(BaseReporter):
    """Generate interactive HTML report with Chart.js visualizations."""

    name = "html"
    extension = "html"

    def __init__(self):
        self.env = Environment(
            loader=FileSystemLoader("."),
            autoescape=select_autoescape(["html", "xml"]),
        )
        self.template = self.env.from_string(HTML_TEMPLATE)

    def _prepare_chart_data(self, metrics: dict[str, float]) -> dict[str, Any]:
        """Extract @K metrics for charts."""
        recall_labels = []
        recall_values = []
        precision_labels = []
        precision_values = []
        ndcg_labels = []
        ndcg_values = []

        for key, value in metrics.items():
            if key.startswith("recall@"):
                k = key.split("@")[1]
                recall_labels.append(f"@{k}")
                recall_values.append(value)
            elif key.startswith("precision@"):
                k = key.split("@")[1]
                precision_labels.append(f"@{k}")
                precision_values.append(value)
            elif key.startswith("ndcg@"):
                k = key.split("@")[1]
                ndcg_labels.append(f"@{k}")
                ndcg_values.append(value)

        return {
            "recall": {"labels": recall_labels, "values": recall_values},
            "precision": {"labels": precision_labels, "values": precision_values},
            "ndcg": {"labels": ndcg_labels, "values": ndcg_values},
        }

    def generate(self, result: EvaluationResult, output_dir: Path) -> Path:
        output_path = self.get_output_path(output_dir, result.run_id)

        chart_data = self._prepare_chart_data(
            result.retrieval_metrics.to_dict() if result.retrieval_metrics else {}
        )

        html = self.template.render(
            run_id=result.run_id,
            retriever=result.retriever_name,
            num_queries=len(result.results),
            retrieval_metrics=result.retrieval_metrics.to_dict() if result.retrieval_metrics else {},
            system_metrics=result.system_metrics.to_dict() if result.system_metrics else {},
            config={
                "top_k": result.config.top_k if result.config else 10,
                "dataset": result.config.dataset.name if result.config and result.config.dataset else "unknown",
                "batch_size": result.config.batch_size if result.config else 1,
            },
            query_results=[r.to_dict() for r in result.results[:50]],  # Limit to 50 for performance
            recall_chart_data=chart_data["recall"],
            precision_chart_data=chart_data["precision"],
            ndcg_chart_data=chart_data["ndcg"],
        )

        output_path.write_text(html, encoding="utf-8")
        logger.info("HTML report generated", path=str(output_path))
        return output_path
