from io import BytesIO

from pypdf import PdfWriter
from pypdf.generic import (
    DecodedStreamObject,
    DictionaryObject,
    NameObject,
)

from app.parsers import parse_document


def text_pdf_bytes() -> bytes:
    writer = PdfWriter()
    page = writer.add_blank_page(width=612, height=792)
    font = DictionaryObject(
        {
            NameObject("/Type"): NameObject("/Font"),
            NameObject("/Subtype"): NameObject("/Type1"),
            NameObject("/BaseFont"): NameObject("/Helvetica"),
        }
    )
    page[NameObject("/Resources")] = DictionaryObject(
        {
            NameObject("/Font"): DictionaryObject(
                {NameObject("/F1"): writer._add_object(font)}
            )
        }
    )
    content = DecodedStreamObject()
    content.set_data(
        (
            b"BT /F1 12 Tf 72 720 Td "
            b"(EvidenceLens extracts embedded PDF text for retrieval, "
            b"citation, verification, and repeatable evaluation workflows.) "
            b"Tj ET"
        )
    )
    page[NameObject("/Contents")] = writer._add_object(content)
    output = BytesIO()
    writer.write(output)
    return output.getvalue()


def test_parse_document_extracts_text_from_pdf() -> None:
    text, media_type = parse_document("evidence.pdf", text_pdf_bytes())

    assert media_type == "application/pdf"
    assert "EvidenceLens extracts embedded PDF text" in text
