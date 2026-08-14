"use client";

import { useMemo, useState } from "react";
import Link from "next/link";

type Detail = {
  id: string;
  category: string;
  should_answer: boolean;
  expected_document_ids: string[];
  retrieved_document_ids: string[];
  recall_at_3: number;
  refused: boolean;
  citation_coverage: number;
  top_score: number;
  elapsed_ms: number;
};

type CategoryReport = {
  category: string;
  cases: number;
  recall_at_3: number | null;
  mean_reciprocal_rank: number | null;
  refusal_accuracy: number | null;
};

type Run = {
  id: string;
  label: string;
  retrieval_mode: string;
  embedding_provider: string | null;
  cases: number;
  recall_at_1: number;
  recall_at_3: number;
  recall_at_5: number;
  mean_reciprocal_rank: number;
  ndcg_at_5: number;
  refusal_accuracy: number;
  citation_coverage: number;
  latency_p50_ms: number;
  latency_p95_ms: number;
  failures: number;
  categories: CategoryReport[];
  details: Detail[];
};

type EvaluationReport = {
  release: string;
  generatedAt: string;
  suite: string;
  environment: {
    python: string;
    platform: string;
    implementation: string;
  };
  dataset: {
    version: string;
    title: string;
    documents: number;
    chunks: number;
    cases: number;
    sha256: string;
    categories: Record<string, number>;
    provenance: {
      source: string;
      copyrightPolicy: string;
      language: string;
    };
  };
  runs: Run[];
};

const categoryLabels: Record<string, string> = {
  all: "全部案例",
  direct: "直接问题",
  paraphrase: "语义改写",
  cross: "跨文档",
  adversarial: "对抗问题",
  unanswerable: "应拒答",
};

function percent(value: number) {
  return `${Math.round(value * 100)}%`;
}

function isFailure(detail: Detail) {
  return detail.should_answer
    ? detail.recall_at_3 < 1 || detail.refused
    : !detail.refused;
}

export default function EvaluationDashboard({ report }: { report: EvaluationReport }) {
  const bestRun = useMemo(
    () =>
      [...report.runs].sort(
        (left, right) =>
          right.recall_at_3 + right.refusal_accuracy -
          (left.recall_at_3 + left.refusal_accuracy),
      )[0],
    [report.runs],
  );
  const [selectedRunId, setSelectedRunId] = useState(bestRun.id);
  const [category, setCategory] = useState("all");
  const selectedRun = report.runs.find((run) => run.id === selectedRunId) ?? bestRun;
  const filteredDetails = selectedRun.details.filter(
    (detail) => category === "all" || detail.category === category,
  );
  const failures = filteredDetails.filter(isFailure);
  const generatedDate = new Intl.DateTimeFormat("zh-CN", {
    year: "numeric",
    month: "2-digit",
    day: "2-digit",
  }).format(new Date(report.generatedAt));

  return (
    <main className="app-shell evaluation-shell">
      <header className="topbar">
        <Link className="brand" href="/" aria-label="返回 EvidenceLens 首页">
          <span className="brand-mark" aria-hidden="true"><i /></span>
          <span className="brand-copy">EvidenceLens<small>EVALUATION LAB</small></span>
        </Link>
        <nav className="top-links" aria-label="主导航">
          <Link href="/">检索实验</Link>
          <Link className="active" href="/evaluation">评测报告</Link>
          <span className="version-pill">V0.4</span>
        </nav>
      </header>

      <section className="evaluation-hero">
        <div className="evaluation-count">
          <span>BENCHMARK / 2026</span>
          <strong>{report.dataset.cases}</strong>
          <small>CASES</small>
        </div>
        <div className="evaluation-intro">
          <p className="eyebrow">MEASURE THE FAILURE</p>
          <h1>让失败<br /><em>可以被看见。</em></h1>
          <p>
            同一批原创课程语料，同时测试关键词、哈希向量与本地 BGE
            语义检索。不是为了制造满分，而是定位系统在哪类问题上失去证据。
          </p>
        </div>
        <aside className="evaluation-stamp">
          <span>BEST CURRENT RUN</span>
          <strong>{bestRun.label}</strong>
          <dl>
            <div><dt>Recall@3</dt><dd>{percent(bestRun.recall_at_3)}</dd></div>
            <div><dt>拒答准确率</dt><dd>{percent(bestRun.refusal_accuracy)}</dd></div>
            <div><dt>P95 延迟</dt><dd>{bestRun.latency_p95_ms.toFixed(1)} ms</dd></div>
          </dl>
        </aside>
      </section>

      <section className="evaluation-facts" aria-label="评测集信息">
        <div><span>01</span><strong>{report.dataset.documents}</strong><small>原创技术卡片</small></div>
        <div><span>02</span><strong>{report.dataset.chunks}</strong><small>可追溯片段</small></div>
        <div><span>03</span><strong>{report.runs.length}</strong><small>检索配置</small></div>
        <div><span>04</span><strong>{generatedDate}</strong><small>报告生成日期</small></div>
      </section>

      <section className="benchmark-section">
        <div className="benchmark-heading">
          <div><span>01</span><p className="kicker">MODE COMPARISON</p></div>
          <h2>五种检索配置，<br />同一套问题。</h2>
          <p>条形越长代表指标越高；延迟单独展示，不参与最佳配置排序。</p>
        </div>
        <div className="run-grid">
          {report.runs.map((run) => (
            <button
              key={run.id}
              className={`run-card ${selectedRun.id === run.id ? "selected" : ""}`}
              onClick={() => setSelectedRunId(run.id)}
              aria-pressed={selectedRun.id === run.id}
            >
              <div className="run-card-head"><span>{run.retrieval_mode}</span><small>{run.embedding_provider ?? "none"}</small></div>
              <strong>{run.label}</strong>
              <MetricBar label="Recall@3" value={run.recall_at_3} />
              <MetricBar label="MRR@5" value={run.mean_reciprocal_rank} />
              <MetricBar label="拒答" value={run.refusal_accuracy} />
              <div className="run-foot"><span>P95 {run.latency_p95_ms.toFixed(1)} ms</span><span>{run.failures} failures</span></div>
            </button>
          ))}
        </div>
      </section>

      <section className="failure-lab">
        <div className="failure-controls">
          <div>
            <p className="kicker">FAILURE EXPLORER</p>
            <h2>{selectedRun.label}</h2>
            <p>筛选案例类型，查看 Top 3 未完整命中或没有正确拒答的样例。</p>
          </div>
          <div className="category-filter" aria-label="案例分类">
            {["all", "direct", "paraphrase", "cross", "adversarial", "unanswerable"].map((item) => (
              <button
                key={item}
                className={category === item ? "active" : ""}
                onClick={() => setCategory(item)}
                aria-pressed={category === item}
              >
                {categoryLabels[item]}
              </button>
            ))}
          </div>
        </div>
        <div className="failure-summary">
          <span>{failures.length}</span>
          <p>个失败 / {filteredDetails.length} 个当前筛选案例</p>
        </div>
        <div className="failure-list">
          {failures.length === 0 ? (
            <div className="no-failures"><strong>0</strong><p>当前筛选下没有触发失败规则。</p></div>
          ) : failures.map((detail) => (
            <article className="failure-row" key={detail.id}>
              <div className="failure-id"><span>{detail.id}</span><small>{categoryLabels[detail.category]}</small></div>
              <div><small>EXPECTED</small><p>{detail.expected_document_ids.join(" · ") || "REFUSE"}</p></div>
              <div><small>RETRIEVED</small><p>{detail.retrieved_document_ids.slice(0, 3).join(" · ") || "NONE"}</p></div>
              <div className="failure-result">
                <span className={detail.refused === !detail.should_answer ? "pass" : "fail"}>
                  {detail.refused ? "REFUSED" : "ANSWERED"}
                </span>
                <small>score {detail.top_score.toFixed(3)} · {detail.elapsed_ms.toFixed(1)} ms</small>
              </div>
            </article>
          ))}
        </div>
      </section>

      <section className="disclosure-grid">
        <article>
          <span>DATASET</span>
          <h3>原创语料，不上传课件</h3>
          <p>{report.dataset.provenance.source}。{report.dataset.provenance.copyrightPolicy}。</p>
        </article>
        <article>
          <span>BOUNDARY</span>
          <h3>这不是生产质量声明</h3>
          <p>数据集规模有限，阈值仍需外部样本验证。哈希向量只是可复现基线，不等同于语义模型。</p>
        </article>
        <article>
          <span>REPRODUCIBILITY</span>
          <h3>报告可以重新生成</h3>
          <p>数据集 SHA-256：<code>{report.dataset.sha256.slice(0, 16)}</code>。运行环境使用 Python {report.environment.python}。</p>
        </article>
      </section>

      <footer>
        <div><strong>EvidenceLens</strong><span>V0.4 · EVALUATION & DELIVERY</span></div>
        <p>分数不是结论，<br />失败才是下一步。</p>
        <Link href="/">返回检索实验 →</Link>
      </footer>
    </main>
  );
}

function MetricBar({ label, value }: { label: string; value: number }) {
  return (
    <div className="metric-bar">
      <div><span>{label}</span><strong>{percent(value)}</strong></div>
      <i><b style={{ width: `${Math.max(value * 100, 2)}%` }} /></i>
    </div>
  );
}
