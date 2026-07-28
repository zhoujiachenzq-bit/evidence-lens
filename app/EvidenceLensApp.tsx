"use client";

import { useMemo, useState } from "react";
import {
  answerQuestion,
  buildIndex,
  type AnswerResult,
  type SourceDocument,
} from "../lib/rag";

const starterDocuments: SourceDocument[] = [
  {
    id: "job-research",
    title: "2026 AI 应用岗位调研",
    label: "岗位情报",
    text: `多份 2026 年大模型应用开发岗位强调 Python 工程能力，而不是只理解大模型概念。常见要求包括 FastAPI 或 Flask、HTTP API、JSON、Linux、Git，以及能够独立完成模块开发。

RAG 岗位通常要求掌握文档解析、文本切分、Embedding、向量检索、Rerank、知识库构建和效果评测。企业更关注是否有真实项目落地、是否能解释检索指标，以及是否能降低没有证据支撑的回答。

Agent 岗位经常提到 Tool Calling、工作流编排、LangGraph 或类似框架、自检闭环和可观测性。Docker、自动化测试、部署和清晰文档会让学生项目更接近工程交付。

许多日常实习要求连续三到六个月，每周到岗四天以上。短期求职者需要诚实说明时间窗口，并用高质量开源项目补充实习时长不足带来的证据缺口。`,
  },
  {
    id: "rag-principles",
    title: "可追溯 RAG 设计原则",
    label: "工程笔记",
    text: `一个可信的 RAG 系统应当把回答与证据分开保存。每条引用需要包含文档名、片段编号、原文和检索分数，使用户能够回到来源核对。

检索质量不能只凭主观感受。最小评测集应包含问题、期望命中的文档和关键事实，并计算 Recall@K、MRR 或命中率。生成质量还应检查引用完整性、事实支持率和拒答行为。

当检索结果相关性不足时，系统应当明确拒答，而不是继续组织看似流畅的文字。置信度只是辅助信号，必须说明它由哪些可观察指标计算得到。

工程实现需要把解析、切分、索引、检索、生成和验证解耦。这样可以单独替换向量数据库、Embedding 模型或大模型，也便于针对每一层编写测试。`,
  },
  {
    id: "evaluation",
    title: "答案验证清单",
    label: "评测规范",
    text: `验证器首先检查答案是否包含引用，然后确认每个引用都指向实际检索到的片段。引用编号缺失、重复或越界都应判定为失败。

验证器还要检查答案中的关键陈述能否在证据片段中找到对应信息。纯提取式答案风险较低，但仍可能因为断章取义而误导，因此界面必须同时展示完整证据片段。

一个合格的演示应记录检索耗时、返回片段数量、最佳匹配分数和置信等级。项目文档需要公开已知限制，例如中文分词简单、没有语义向量、没有生产级权限控制等。

评测不是为了制造一个漂亮分数，而是为了暴露系统在哪些问题上会失败。拒答样例、对抗问题和无关文档测试与成功样例同样重要。`,
  },
];

const prompts = [
  "一个合格的 RAG 项目应该展示哪些工程能力？",
  "为什么答案必须附带引用？",
  "短期实习时间不足时应该如何补充证据？",
];

function emptyResult(): AnswerResult {
  return {
    answer: "选择一个问题，运行检索后查看带证据的回答。",
    citations: [],
    verification: {
      status: "idle",
      label: "等待分析",
      checks: [],
    },
    metrics: {
      indexedChunks: 0,
      retrievedChunks: 0,
      topScore: 0,
      confidence: "—",
      elapsedMs: 0,
    },
  };
}

export default function EvidenceLensApp() {
  const [documents, setDocuments] =
    useState<SourceDocument[]>(starterDocuments);
  const [selectedIds, setSelectedIds] = useState<string[]>(
    starterDocuments.map((document) => document.id),
  );
  const [question, setQuestion] = useState(prompts[0]);
  const [customText, setCustomText] = useState("");
  const [result, setResult] = useState<AnswerResult>(emptyResult);
  const [isRunning, setIsRunning] = useState(false);

  const activeDocuments = useMemo(
    () => documents.filter((document) => selectedIds.includes(document.id)),
    [documents, selectedIds],
  );

  function toggleDocument(id: string) {
    setSelectedIds((current) =>
      current.includes(id)
        ? current.filter((item) => item !== id)
        : [...current, id],
    );
  }

  function addDocument() {
    const text = customText.trim();
    if (text.length < 80) return;
    const id = `custom-${Date.now()}`;
    setDocuments((current) => [
      ...current,
      {
        id,
        title: `自定义材料 ${current.length - starterDocuments.length + 1}`,
        label: "本地材料",
        text,
      },
    ]);
    setSelectedIds((current) => [...current, id]);
    setCustomText("");
  }

  function runAnalysis() {
    if (!question.trim() || activeDocuments.length === 0) return;
    setIsRunning(true);
    window.setTimeout(() => {
      const index = buildIndex(activeDocuments);
      setResult(answerQuestion(index, question, 3));
      setIsRunning(false);
    }, 260);
  }

  return (
    <main className="app-shell">
      <header className="topbar">
        <a className="brand" href="#top" aria-label="EvidenceLens 首页">
          <span className="brand-mark">EL</span>
          <span>
            EvidenceLens
            <small>可追溯 RAG 实验室</small>
          </span>
        </a>
        <div className="status-row">
          <span className="status-dot" aria-hidden="true" />
          本地检索模式
          <span className="privacy-pill">材料不上传</span>
        </div>
      </header>

      <section className="hero" id="top">
        <div className="hero-copy">
          <p className="eyebrow">EVIDENCE-FIRST RESEARCH</p>
          <h1>
            先找到证据，
            <br />
            再组织答案。
          </h1>
          <p className="hero-lead">
            一个可解释的检索增强研究助手。每个结论都附带原文片段、匹配分数和验证结果。
          </p>
        </div>
        <div className="pipeline-card" aria-label="RAG 分析流程">
          <div className="pipeline-heading">
            <span>当前流水线</span>
            <strong>DETERMINISTIC · V0.1</strong>
          </div>
          <ol className="pipeline">
            {["切分材料", "BM25 检索", "证据组装", "引用验证"].map(
              (step, index) => (
                <li key={step}>
                  <span>{String(index + 1).padStart(2, "0")}</span>
                  {step}
                </li>
              ),
            )}
          </ol>
        </div>
      </section>

      <section className="metric-strip" aria-label="分析指标">
        <Metric
          label="INDEXED"
          value={String(result.metrics.indexedChunks).padStart(2, "0")}
          detail="片段已索引"
        />
        <Metric
          label="RETRIEVED"
          value={String(result.metrics.retrievedChunks).padStart(2, "0")}
          detail="片段已召回"
        />
        <Metric
          label="TOP SCORE"
          value={result.metrics.topScore.toFixed(2)}
          detail="最佳匹配"
        />
        <Metric
          label="CONFIDENCE"
          value={result.metrics.confidence}
          detail={`${result.metrics.elapsedMs.toFixed(1)} ms`}
        />
      </section>

      <section className="release-note" aria-label="EvidenceLens v0.2 工程进展">
        <div className="release-label">
          <span>V0.2</span>
          PYTHON SERVICE
        </div>
        <div className="release-copy">
          <strong>FastAPI + SQLite 后端已经完成</strong>
          <p>
            支持 TXT、Markdown 和文本型 PDF 解析、持久化文档库、查询接口与
            OpenAPI 文档，11 项 Python 测试全部通过。
          </p>
        </div>
        <div className="release-boundary">
          <span>线上边界</span>
          当前页面仍使用浏览器内的确定性检索核心，不上传或保存你的材料。
        </div>
      </section>

      <section className="workspace">
        <aside className="source-panel">
          <div className="section-heading">
            <div>
              <p className="kicker">01 · SOURCE SET</p>
              <h2>证据库</h2>
            </div>
            <span>{activeDocuments.length}/{documents.length}</span>
          </div>

          <div className="document-list">
            {documents.map((document) => {
              const selected = selectedIds.includes(document.id);
              return (
                <button
                  className={`document-card ${selected ? "selected" : ""}`}
                  key={document.id}
                  onClick={() => toggleDocument(document.id)}
                  aria-pressed={selected}
                >
                  <span className="doc-index">
                    {String(documents.indexOf(document) + 1).padStart(2, "0")}
                  </span>
                  <span className="doc-copy">
                    <strong>{document.title}</strong>
                    <small>{document.label} · {document.text.length} 字符</small>
                  </span>
                  <span className="check">{selected ? "✓" : "+"}</span>
                </button>
              );
            })}
          </div>

          <label className="paste-box">
            <span>添加自己的材料</span>
            <textarea
              value={customText}
              onChange={(event) => setCustomText(event.target.value)}
              placeholder="粘贴至少 80 字的论文摘要、课程笔记或技术文档…"
            />
          </label>
          <button
            className="secondary-button"
            onClick={addDocument}
            disabled={customText.trim().length < 80}
          >
            加入本地证据库
          </button>
        </aside>

        <div className="analysis-panel">
          <div className="query-card">
            <div className="section-heading query-heading">
              <div>
                <p className="kicker">02 · QUERY</p>
                <h2>提出一个可验证的问题</h2>
              </div>
              <span>⌘↵</span>
            </div>
            <textarea
              className="query-input"
              value={question}
              onChange={(event) => setQuestion(event.target.value)}
              onKeyDown={(event) => {
                if ((event.metaKey || event.ctrlKey) && event.key === "Enter") {
                  runAnalysis();
                }
              }}
              aria-label="研究问题"
            />
            <div className="prompt-row">
              {prompts.map((prompt) => (
                <button key={prompt} onClick={() => setQuestion(prompt)}>
                  {prompt}
                </button>
              ))}
            </div>
            <button
              className="primary-button"
              onClick={runAnalysis}
              disabled={
                isRunning ||
                activeDocuments.length === 0 ||
                question.trim().length === 0
              }
            >
              <span>{isRunning ? "正在检索…" : "运行证据分析"}</span>
              <span aria-hidden="true">↗</span>
            </button>
          </div>

          <article className="answer-card" aria-live="polite">
            <div className="answer-topline">
              <p className="kicker">03 · GROUNDED ANSWER</p>
              <VerificationBadge result={result} />
            </div>
            <p className="answer-text">{result.answer}</p>
            {result.verification.checks.length > 0 && (
              <div className="check-grid">
                {result.verification.checks.map((check) => (
                  <span key={check.label}>
                    <b>{check.passed ? "✓" : "!"}</b>
                    {check.label}
                  </span>
                ))}
              </div>
            )}
          </article>

          <section className="evidence-section">
            <div className="section-heading compact">
              <div>
                <p className="kicker">04 · EVIDENCE</p>
                <h2>命中的原文片段</h2>
              </div>
              <span>{result.citations.length} 条</span>
            </div>
            <div className="citation-list">
              {result.citations.length === 0 ? (
                <div className="empty-evidence">
                  运行一次分析后，这里会显示原文、文档来源和检索分数。
                </div>
              ) : (
                result.citations.map((citation) => (
                  <article className="citation-card" key={citation.chunkId}>
                    <div className="citation-meta">
                      <span>【{citation.number}】</span>
                      <strong>{citation.title}</strong>
                      <small>SCORE {citation.score.toFixed(3)}</small>
                    </div>
                    <p>{citation.text}</p>
                  </article>
                ))
              )}
            </div>
          </section>
        </div>
      </section>

      <footer>
        <span>EvidenceLens v0.2</span>
        <p>透明检索 · 明确拒答 · 可重复评测</p>
        <span>Built by Jiachen Zhou</span>
      </footer>
    </main>
  );
}

function Metric({
  label,
  value,
  detail,
}: {
  label: string;
  value: string;
  detail: string;
}) {
  return (
    <div className="metric">
      <p>{label}</p>
      <strong>{value}</strong>
      <span>{detail}</span>
    </div>
  );
}

function VerificationBadge({ result }: { result: AnswerResult }) {
  const status = result.verification.status;
  return (
    <span className={`verification-badge ${status}`}>
      <i aria-hidden="true" />
      {result.verification.label}
    </span>
  );
}
