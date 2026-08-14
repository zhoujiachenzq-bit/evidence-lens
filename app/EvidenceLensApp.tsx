"use client";

import { useEffect, useMemo, useState } from "react";
import Link from "next/link";
import {
  answerQuestion,
  buildIndex,
  type AnswerResult,
  type RetrievalMode,
  type SourceDocument,
} from "../lib/rag";

const API_BASE =
  process.env.NEXT_PUBLIC_EVIDENCE_API_BASE ?? "http://127.0.0.1:8000";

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

const retrievalModes: Array<{
  value: RetrievalMode;
  label: string;
  detail: string;
}> = [
  { value: "lexical", label: "关键词", detail: "BM25" },
  { value: "vector", label: "向量", detail: "VECTOR" },
  { value: "hybrid", label: "混合", detail: "HYBRID" },
];

type BackendHealth = {
  status: "ok";
  answer_provider: string | null;
  embedding_provider: string;
  documents: number;
  chunks: number;
};

type ApiQueryResponse = {
  answer: string;
  citations: Array<{
    number: number;
    chunk_id: string;
    title: string;
    text: string;
    score: number;
    lexical_score: number;
    vector_score: number;
  }>;
  verification: AnswerResult["verification"];
  metrics: {
    indexed_chunks: number;
    retrieved_chunks: number;
    top_score: number;
    confidence: AnswerResult["metrics"]["confidence"];
    elapsed_ms: number;
    retrieval_mode: RetrievalMode;
    embedding_provider: string | null;
    answer_mode: string;
    citation_coverage: number;
  };
};

function emptyResult(): AnswerResult {
  return {
    answer: "选择一个问题，运行检索后查看带证据的回答。",
    citations: [],
    verification: { status: "idle", label: "等待分析", checks: [] },
    metrics: {
      indexedChunks: 0,
      retrievedChunks: 0,
      topScore: 0,
      confidence: "—",
      elapsedMs: 0,
      retrievalMode: "hybrid",
      citationCoverage: 0,
    },
  };
}

function mapApiResult(response: ApiQueryResponse): AnswerResult {
  return {
    answer: response.answer,
    citations: response.citations.map((citation) => ({
      number: citation.number,
      chunkId: citation.chunk_id,
      title: citation.title,
      text: citation.text,
      score: citation.score,
      lexicalScore: citation.lexical_score,
      vectorScore: citation.vector_score,
    })),
    verification: response.verification,
    metrics: {
      indexedChunks: response.metrics.indexed_chunks,
      retrievedChunks: response.metrics.retrieved_chunks,
      topScore: response.metrics.top_score,
      confidence: response.metrics.confidence,
      elapsedMs: response.metrics.elapsed_ms,
      retrievalMode: response.metrics.retrieval_mode,
      citationCoverage: response.metrics.citation_coverage,
    },
  };
}

export default function EvidenceLensApp() {
  const [documents, setDocuments] = useState<SourceDocument[]>(starterDocuments);
  const [selectedIds, setSelectedIds] = useState<string[]>(
    starterDocuments.map((document) => document.id),
  );
  const [question, setQuestion] = useState(prompts[0]);
  const [customText, setCustomText] = useState("");
  const [result, setResult] = useState<AnswerResult>(emptyResult);
  const [isRunning, setIsRunning] = useState(false);
  const [retrievalMode, setRetrievalMode] = useState<RetrievalMode>("hybrid");
  const [backendHealth, setBackendHealth] = useState<BackendHealth | null>(null);
  const [backendState, setBackendState] = useState<
    "checking" | "connected" | "unavailable"
  >("unavailable");
  const [executionLabel, setExecutionLabel] = useState("等待运行");
  const [notice, setNotice] = useState<string | null>(null);

  const activeDocuments = useMemo(
    () => documents.filter((document) => selectedIds.includes(document.id)),
    [documents, selectedIds],
  );

  useEffect(() => {
    const localHost = /^(localhost|127\.0\.0\.1)$/.test(window.location.hostname);
    if (!localHost) return;

    const controller = new AbortController();
    fetch(`${API_BASE}/health`, { signal: controller.signal })
      .then(async (response) => {
        if (!response.ok) throw new Error("后端未就绪");
        return (await response.json()) as BackendHealth;
      })
      .then((health) => {
        setBackendHealth(health);
        setBackendState("connected");
      })
      .catch((error: unknown) => {
        if (error instanceof DOMException && error.name === "AbortError") return;
        setBackendState("unavailable");
      });

    return () => controller.abort();
  }, []);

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

  async function runRemoteAnalysis(): Promise<{
    result: AnswerResult;
    engine: string;
  }> {
    const documentIds = await Promise.all(
      activeDocuments.map(async (document) => {
        const response = await fetch(`${API_BASE}/v1/documents/text`, {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ title: document.title, text: document.text }),
        });
        if (!response.ok) throw new Error("材料写入失败");
        const payload = (await response.json()) as { id: string };
        return payload.id;
      }),
    );

    const response = await fetch(`${API_BASE}/v1/query`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        question,
        top_k: 3,
        retrieval_mode: retrievalMode,
        answer_mode: backendHealth?.answer_provider ? "llm" : "extractive",
        document_ids: documentIds,
      }),
    });
    if (!response.ok) throw new Error("分析请求失败");
    const payload = (await response.json()) as ApiQueryResponse;
    return { result: mapApiResult(payload), engine: payload.metrics.answer_mode };
  }

  async function runAnalysis() {
    if (!question.trim() || activeDocuments.length === 0) return;
    setIsRunning(true);
    setNotice(null);

    try {
      if (backendState === "connected") {
        const remote = await runRemoteAnalysis();
        setResult(remote.result);
        setExecutionLabel(
          remote.engine.includes("deepseek") ? "DeepSeek · API" : "Python API",
        );
      } else {
        const index = buildIndex(activeDocuments);
        setResult(answerQuestion(index, question, 3, retrievalMode));
        setExecutionLabel("浏览器本地演示");
      }
    } catch {
      const index = buildIndex(activeDocuments);
      setResult(answerQuestion(index, question, 3, retrievalMode));
      setExecutionLabel("浏览器本地降级");
      setBackendState("unavailable");
      setNotice("本机 API 连接中断，已自动切换为浏览器检索。");
    } finally {
      setIsRunning(false);
    }
  }

  const backendLabel =
    backendState === "checking"
      ? "正在检测 API"
      : backendState === "connected"
        ? backendHealth?.answer_provider
          ? "DeepSeek 已连接"
          : "Python API 已连接"
        : "本地演示模式";

  return (
    <main className="app-shell" id="top">
      <header className="topbar">
        <a className="brand" href="#top" aria-label="EvidenceLens 首页">
          <span className="brand-mark" aria-hidden="true">
            <i />
          </span>
          <span className="brand-copy">
            EvidenceLens
            <small>TRACEABLE RAG STUDIO</small>
          </span>
        </a>
        <div className="topbar-actions">
          <nav className="top-links" aria-label="主导航">
            <Link className="active" href="/">检索实验</Link>
            <Link href="/evaluation">评测报告</Link>
          </nav>
          <div className="status-row" aria-live="polite">
            <span className={`status-dot ${backendState}`} aria-hidden="true" />
            {backendLabel}
            <span className="version-pill">V0.4</span>
          </div>
        </div>
      </header>

      <section className="hero">
        <div className="hero-index">
          <span>01</span>
          <p>Evidence-first<br />AI research</p>
        </div>
        <div className="hero-copy">
          <p className="eyebrow">GROUND EVERY ANSWER</p>
          <h1>
            证据，
            <br />
            <em>不靠感觉。</em>
          </h1>
          <p className="hero-lead">
            先检索，再生成。每个结论都带原文、分数和可回查的引用。
          </p>
        </div>
        <div className="lens-stage" aria-label="EvidenceLens 分析流程">
          <div className="lens-orbit"><span>EL</span></div>
          <ol>
            {["切分材料", "混合检索", "LLM 生成", "引用验证"].map(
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

      <section className="release-note" aria-label="v0.4 更新说明">
        <div className="release-label"><span>NEW</span> V0.4</div>
        <strong>44 条分层案例，让检索效果和失败边界都有证据。</strong>
        <p><Link href="/evaluation">查看 BM25、哈希向量与本地 BGE 的完整评测 →</Link></p>
      </section>

      <section className="metric-grid" aria-label="本次分析指标">
        <Metric index="01" label="INDEXED" value={String(result.metrics.indexedChunks).padStart(2, "0")} detail="已索引片段" />
        <Metric index="02" label="RETRIEVED" value={String(result.metrics.retrievedChunks).padStart(2, "0")} detail="已命中证据" />
        <Metric index="03" label="TOP SCORE" value={result.metrics.topScore.toFixed(2)} detail={result.metrics.retrievalMode.toUpperCase()} />
        <Metric index="04" label="COVERAGE" value={`${Math.round(result.metrics.citationCoverage * 100)}%`} detail={`${result.metrics.confidence}置信 · ${result.metrics.elapsedMs.toFixed(0)}ms`} />
      </section>

      <section className="workspace">
        <aside className="source-panel">
          <SectionHeading index="01" kicker="SOURCE SET" title="证据库" meta={`${activeDocuments.length}/${documents.length}`} />
          <div className="document-list">
            {documents.map((document, index) => {
              const selected = selectedIds.includes(document.id);
              return (
                <button
                  className={`document-card ${selected ? "selected" : ""}`}
                  key={document.id}
                  onClick={() => toggleDocument(document.id)}
                  aria-pressed={selected}
                >
                  <span className="doc-index">{String(index + 1).padStart(2, "0")}</span>
                  <span className="doc-copy">
                    <strong>{document.title}</strong>
                    <small>{document.label} · {document.text.length} 字</small>
                  </span>
                  <span className="check">{selected ? "✓" : "+"}</span>
                </button>
              );
            })}
          </div>

          <label className="paste-box">
            <span>添加你的材料</span>
            <textarea
              value={customText}
              onChange={(event) => setCustomText(event.target.value)}
              placeholder="粘贴至少 80 字的论文摘要、课程笔记或技术文档…"
            />
          </label>
          <button className="secondary-button" onClick={addDocument} disabled={customText.trim().length < 80}>
            <span>加入证据库</span><span>→</span>
          </button>
        </aside>

        <div className="analysis-panel">
          <section className="query-card">
            <SectionHeading index="02" kicker="QUERY" title="提出可验证的问题" meta="CTRL ↵" />
            <div className="retrieval-switch" aria-label="检索模式">
              {retrievalModes.map((mode) => (
                <button
                  key={mode.value}
                  className={retrievalMode === mode.value ? "active" : ""}
                  onClick={() => setRetrievalMode(mode.value)}
                  aria-pressed={retrievalMode === mode.value}
                >
                  <span>{mode.label}</span><small>{mode.detail}</small>
                </button>
              ))}
            </div>
            <textarea
              className="query-input"
              value={question}
              onChange={(event) => setQuestion(event.target.value)}
              onKeyDown={(event) => {
                if ((event.metaKey || event.ctrlKey) && event.key === "Enter") void runAnalysis();
              }}
              aria-label="研究问题"
            />
            <div className="prompt-row">
              {prompts.map((prompt) => (
                <button key={prompt} onClick={() => setQuestion(prompt)}>{prompt}</button>
              ))}
            </div>
            {notice && <p className="notice" role="status">{notice}</p>}
            <button
              className="primary-button"
              onClick={() => void runAnalysis()}
              disabled={isRunning || activeDocuments.length === 0 || question.trim().length === 0}
            >
              <span>{isRunning ? "正在检索与验证…" : "运行证据分析"}</span>
              <span className="button-arrow" aria-hidden="true">↗</span>
            </button>
          </section>

          <article className="answer-card" aria-live="polite">
            <div className="answer-aside">
              <p className="section-index">03</p>
              <p className="kicker">GROUNDED<br />ANSWER</p>
              <VerificationBadge result={result} />
            </div>
            <div className="answer-main">
              <div className="answer-engine"><span>{executionLabel}</span><span>{result.metrics.retrievalMode.toUpperCase()}</span></div>
              <p className="answer-text">{result.answer}</p>
              {result.verification.checks.length > 0 && (
                <div className="check-grid">
                  {result.verification.checks.map((check) => (
                    <span key={check.label}><b>{check.passed ? "✓" : "!"}</b>{check.label}</span>
                  ))}
                </div>
              )}
            </div>
          </article>

          <section className="evidence-section">
            <SectionHeading index="04" kicker="EVIDENCE" title="命中的原文片段" meta={`${result.citations.length} 条`} />
            <div className="citation-list">
              {result.citations.length === 0 ? (
                <div className="empty-evidence"><span>∅</span><p>运行一次分析后，这里会显示原文、文档来源和检索分数。</p></div>
              ) : (
                result.citations.map((citation) => (
                  <article className="citation-card" key={citation.chunkId}>
                    <div className="citation-number">【{citation.number}】</div>
                    <div className="citation-body"><strong>{citation.title}</strong><p>{citation.text}</p></div>
                    <div className="score-stack">
                      <span><small>FINAL</small>{citation.score.toFixed(3)}</span>
                      <span><small>BM25</small>{citation.lexicalScore.toFixed(3)}</span>
                      <span><small>VECTOR</small>{citation.vectorScore.toFixed(3)}</span>
                    </div>
                  </article>
                ))
              )}
            </div>
          </section>
        </div>
      </section>

      <footer>
        <div><strong>EvidenceLens</strong><span>V0.4 · 2026</span></div>
        <p>先找到证据，再组织答案。</p>
        <Link href="/evaluation">Evaluation report →</Link>
      </footer>
    </main>
  );
}

function SectionHeading({ index, kicker, title, meta }: { index: string; kicker: string; title: string; meta: string }) {
  return (
    <div className="section-heading">
      <span className="section-index">{index}</span>
      <div><p className="kicker">{kicker}</p><h2>{title}</h2></div>
      <span className="section-meta">{meta}</span>
    </div>
  );
}

function Metric({ index, label, value, detail }: { index: string; label: string; value: string; detail: string }) {
  return (
    <div className="metric">
      <span className="metric-index">{index}</span>
      <p>{label}</p>
      <strong>{value}</strong>
      <span>{detail}</span>
    </div>
  );
}

function VerificationBadge({ result }: { result: AnswerResult }) {
  return (
    <span className={`verification-badge ${result.verification.status}`}>
      <i aria-hidden="true" />{result.verification.label}
    </span>
  );
}
