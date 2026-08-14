import type { Metadata } from "next";
import { headers } from "next/headers";
import "./globals.css";

export async function generateMetadata(): Promise<Metadata> {
  const requestHeaders = await headers();
  const host = requestHeaders.get("host") ?? "localhost:3000";
  const localHost = /^(localhost|127\.0\.0\.1)(:\d+)?$/.test(host);
  const protocol = localHost ? "http" : "https";
  const socialImage = `${protocol}://${host}/og-v04.png`;
  const description =
    "一个支持本地语义检索、44 条分层评测、证据引用和失败分析的 RAG 工程作品集。";

  return {
    title: "EvidenceLens · 证据，不靠感觉",
    description,
    openGraph: {
      title: "EvidenceLens",
      description,
      images: [{ url: socialImage, width: 1728, height: 896 }],
    },
    twitter: {
      card: "summary_large_image",
      title: "EvidenceLens",
      description,
      images: [socialImage],
    },
  };
}

export default function RootLayout({
  children,
}: Readonly<{
  children: React.ReactNode;
}>) {
  return (
    <html lang="zh-CN">
      <body>{children}</body>
    </html>
  );
}
