"""Extract Word body content in document order from a safely read file snapshot."""

from datetime import datetime
from io import BytesIO
from zipfile import BadZipFile

from docx import Document
from docx.oxml.ns import qn
from docx.table import Table
from docx.text.paragraph import Paragraph
from lxml.etree import XMLSyntaxError

from .extraction_types import DocxBlock, ExtractionResult


def _heading_level(paragraph):
    # Word stores outline levels zero-based. Custom styles may inherit one.
    style = paragraph.style
    elements = [paragraph._p]
    visited = set()
    while style is not None and style.style_id not in visited:
        visited.add(style.style_id)
        elements.append(style.element)
        style = style.base_style
    for element in elements:
        level = element.find(f"{qn('w:pPr')}/{qn('w:outlineLvl')}")
        if level is not None:
            n = int(level.get(qn("w:val")))
            return n + 1 if 0 <= n < 9 else None
    return None


def _table_rows(table):
    # row.cells repeats merged cells in every covered grid slot. Keep the grid
    # position with an empty field and emit the actual cell contents only once.
    seen = set()
    for row in table.rows:
        fields = [""] * row.grid_cols_before
        for cell in row.cells:
            parts = []
            if cell._tc not in seen:
                seen.add(cell._tc)
                for block in cell.iter_inner_content():
                    if isinstance(block, Table):
                        parts.extend(_table_rows(block))
                    else:
                        parts.append(block.text)
            fields.append("\n".join(parts))
        fields.extend([""] * row.grid_cols_after)
        yield "\t".join(fields)


def extract_docx(data: bytes) -> ExtractionResult:
    if not data:
        return ExtractionResult("empty")
    try:
        doc = Document(BytesIO(data))
        props = doc.core_properties
        metadata = {}
        for name in ("title", "subject", "author", "keywords", "comments", "category",
                     "created", "modified", "last_modified_by", "last_printed", "revision",
                     "identifier", "language", "version", "content_status"):
            value = getattr(props, name)
            if value is not None and value != "":
                metadata[name] = value.isoformat() if isinstance(value, datetime) else value

        texts, blocks, headings = [], [], []
        offset = table_number = 0

        def append(text, kind, **location):
            nonlocal offset
            end = offset + len(text)
            blocks.append(DocxBlock(kind, offset, end, [name for _, name in headings], **location))
            texts.append(text)
            offset = end + 1

        for block in doc.iter_inner_content():
            if isinstance(block, Paragraph):
                level = _heading_level(block)
                if level is not None:
                    while headings and headings[-1][0] >= level:
                        headings.pop()
                    headings.append((level, block.text))
                append(block.text, "heading" if level else "paragraph", heading_level=level)
            else:
                table_number += 1
                for row_number, text in enumerate(_table_rows(block), 1):
                    append(text, "table_row", table_number=table_number, row_number=row_number)
        text = "\n".join(texts)
        return ExtractionResult("ok" if text.strip() else "empty", text,
                                docx_blocks=tuple(blocks), docx_metadata=metadata)
    except (BadZipFile, KeyError, ValueError, OSError, XMLSyntaxError, RuntimeError):
        return ExtractionResult("corrupt")
