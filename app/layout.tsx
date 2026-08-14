import type { Metadata } from "next";
import { headers } from "next/headers";
import "./globals.css";

export async function generateMetadata(): Promise<Metadata> {
  const requestHeaders = await headers();
  const host = requestHeaders.get("host") ?? "localhost:3000";
  const localHost = /^(localhost|127\.0\.0\.1)(:\d+)?$/.test(host);
  const protocol = localHost ? "http" : "https";
  const socialImage = `${protocol}://${host}/og.png`;
  const description =
    "一个支持混合检索、证据引用和答案覆盖验证的本地优先 RAG 作品集项目。";

  return {
    title: "EvidenceLens · 证据，不靠感觉",
    description,
    openGraph: {
      title: "EvidenceLens",
      description,
      images: [{ url: socialImage, width: 1200, height: 630 }],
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
