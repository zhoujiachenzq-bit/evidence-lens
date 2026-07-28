from __future__ import annotations

from io import BytesIO
from pathlib import Path

from pypdf import PdfReader


MAX_UPLOAD_BYTES = 5 * 1024 * 1024
SUPPORTED_SUFFIXES = {".txt", ".md", ".markdown", ".pdf"}


class DocumentParseError(ValueError):
    pass


def parse_document(filename: str, content: bytes) -> tuple[str, str]:
    if len(content) > MAX_UPLOAD_BYTES:
        raise DocumentParseError("文件不能超过 5 MB。")

    suffix = Path(filename).suffix.lower()
    if suffix not in SUPPORTED_SUFFIXES:
        raise DocumentParseError("仅支持 TXT、Markdown 和 PDF 文件。")

    if suffix == ".pdf":
        try:
            reader = PdfReader(BytesIO(content))
            text = "\n\n".join(
                page_text
                for page in reader.pages
                if (page_text := (page.extract_text() or "").strip())
            )
        except Exception as error:
            raise DocumentParseError("PDF 无法解析或文件已损坏。") from error
        media_type = "application/pdf"
    else:
        try:
            text = content.decode("utf-8-sig")
        except UnicodeDecodeError as error:
            raise DocumentParseError("文本文件必须使用 UTF-8 编码。") from error
        media_type = "text/markdown" if suffix in {".md", ".markdown"} else "text/plain"

    normalized = text.strip()
    if len(normalized) < 80:
        raise DocumentParseError("可提取文本不足 80 个字符。")
    return normalized, media_type
