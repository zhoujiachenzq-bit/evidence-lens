import assert from "node:assert/strict";
import { access, readFile } from "node:fs/promises";
import test from "node:test";

async function render(pathname = "/") {
  const workerUrl = new URL("../dist/server/index.js", import.meta.url);
  workerUrl.searchParams.set("test", `${process.pid}-${Date.now()}`);
  const { default: worker } = await import(workerUrl.href);

  return worker.fetch(
    new Request(`http://localhost${pathname}`, {
      headers: { accept: "text/html" },
    }),
    {
      ASSETS: {
        fetch: async () => new Response("Not found", { status: 404 }),
      },
    },
    {
      waitUntil() {},
      passThroughOnException() {},
    },
  );
}

test("server-renders the EvidenceLens application", async () => {
  const response = await render();
  assert.equal(response.status, 200);
  assert.match(response.headers.get("content-type") ?? "", /^text\/html\b/i);

  const html = await response.text();
  assert.match(html, /<title>EvidenceLens/);
  assert.match(html, /EvidenceLens/);
  assert.match(html, /证据，/);
  assert.match(html, /不靠感觉/);
  assert.match(html, /TRACEABLE RAG STUDIO/);
  assert.match(html, /44 条分层案例/);
  assert.doesNotMatch(
    html,
    /codex-preview|Your site is taking shape|react-loading-skeleton/i,
  );
});

test("keeps production metadata and removes starter preview code", async () => {
  const [page, layout, packageJson] = await Promise.all([
    readFile(new URL("../app/page.tsx", import.meta.url), "utf8"),
    readFile(new URL("../app/layout.tsx", import.meta.url), "utf8"),
    readFile(new URL("../package.json", import.meta.url), "utf8"),
  ]);

  assert.match(page, /<EvidenceLensApp \/>/);
  assert.match(layout, /generateMetadata/);
  assert.match(layout, /\/og-v04\.png/);
  assert.match(packageJson, /"name": "evidence-lens"/);
  assert.doesNotMatch(packageJson, /react-loading-skeleton/);

  await Promise.all([
    assert.rejects(access(new URL("../app/_sites-preview", import.meta.url))),
    access(new URL("../public/og-v04.png", import.meta.url)),
  ]);
});

test("server-renders the public evaluation dashboard", async () => {
  const response = await render("/evaluation");
  assert.equal(response.status, 200);

  const html = await response.text();
  assert.match(html, /让失败/);
  assert.match(html, /可以被看见/);
  assert.match(html, /44/);
  assert.match(html, /BM25 \+ BGE/);
  assert.match(html, /原创语料，不上传课件/);
});
