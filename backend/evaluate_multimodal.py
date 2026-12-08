"""Phase 3 multimodal retrieval evaluation across PDF, DOCX, OCR, scanned PDF, CLIP, and unified search."""

from contextlib import closing
from dataclasses import dataclass
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory

from docx import Document
from PIL import Image, ImageDraw, ImageFont
import pymupdf

from .app.clip_embeddings import CLIP_EMBEDDING_DIM, ClipEmbedder
from .app.embeddings import TextEmbedder
from .app.indexing import index_directory
from .app.keyword_store import KeywordChunkStore
from .app.metadata import MetadataStore
from .app.multimodal import MultimodalSearchRequest, search_multimodal
from .app.search import SearchRequest, VisualSearchRequest, keyword_search_files, search_images
from .app.vector_store import IMAGE_OCR_COLLECTION, TEXT_COLLECTION, TextChunkStore
from .app.visual_store import IMAGE_VISUAL_COLLECTION, VisualImageStore
from .evaluate import (
    CategorySummary,
    EvaluationQuery,
    EvaluationReport,
    QueryEvaluationResult,
    _compute_metrics,
    _summarize,
)


@dataclass(frozen=True)
class MultimodalBenchmarkQuery:
    """One labeled Phase 3 benchmark query targeting exact_text, visual, or multimodal retrieval."""

    category: str
    query: str
    expected: tuple[str, ...]
    project: str | None = None
    extension: str | None = None
    result_type: str | None = None
    collections: tuple[str, ...] | None = None
    min_top_ocr_confidence: float | None = None
    expected_page_number: int | None = None


PHASE3_QUERIES: tuple[MultimodalBenchmarkQuery, ...] = (
    # Exact text queries (tested separately from visual CLIP search)
    MultimodalBenchmarkQuery(
        "exact_text",
        "contingency reserve approval",
        ("OpsDocs/docs/security_policy.pdf",),
        extension=".pdf",
        expected_page_number=3,
    ),
    MultimodalBenchmarkQuery(
        "exact_text",
        "RETRY_BUDGET_EXCEEDED",
        ("OpsDocs/specs/api_contract.docx",),
        extension=".docx",
    ),
    MultimodalBenchmarkQuery(
        "exact_text",
        "VENDOR ACME LEDGER 8450",
        ("OpsDocs/scans/scanned_invoice.pdf",),
        extension=".pdf",
        expected_page_number=2,
    ),
    MultimodalBenchmarkQuery(
        "exact_text",
        "ERR_DEPLOYMENT_LOCKED",
        ("OpsDocs/screenshots/deploy_error.png",),
        extension=".png",
    ),
    MultimodalBenchmarkQuery(
        "exact_text",
        "TOKEN_BUCKET_THROTTLED",
        ("OpsDocs/screenshots/rate_limit.webp",),
        extension=".webp",
    ),
    MultimodalBenchmarkQuery(
        "exact_text",
        "calculate_late_fee_cents",
        ("OpsDocs/src/billing.py",),
        extension=".py",
    ),
    # Visual CLIP text-to-image queries (tested separately on image_visual)
    MultimodalBenchmarkQuery(
        "visual",
        "a bright red circle on white background",
        ("MediaVault/visuals/red_circle.png",),
    ),
    MultimodalBenchmarkQuery(
        "visual",
        "a blue square on dark blue background",
        ("MediaVault/visuals/blue_square.jpg",),
    ),
    MultimodalBenchmarkQuery(
        "visual",
        "a green triangle shape",
        ("MediaVault/visuals/green_triangle.webp",),
    ),
    # Unified multimodal queries spanning text_chunks, image_ocr, image_visual, and FTS5
    MultimodalBenchmarkQuery(
        "multimodal",
        "database backup retention checklist",
        ("OpsDocs/notes/architecture.md",),
        result_type="document",
    ),
    MultimodalBenchmarkQuery(
        "multimodal",
        "contingency reserve approval threshold",
        ("OpsDocs/docs/security_policy.pdf",),
        result_type="document",
        expected_page_number=3,
    ),
    MultimodalBenchmarkQuery(
        "multimodal",
        "retry budget exceeded rate limit",
        ("OpsDocs/specs/api_contract.docx",),
        result_type="document",
    ),
    MultimodalBenchmarkQuery(
        "multimodal",
        "vendor acme ledger total",
        ("OpsDocs/scans/scanned_invoice.pdf",),
        result_type="document",
        expected_page_number=2,
    ),
    MultimodalBenchmarkQuery(
        "multimodal",
        "calculate late fee overdue billing",
        ("OpsDocs/src/billing.py",),
        result_type="code",
    ),
    MultimodalBenchmarkQuery(
        "multimodal",
        "deployment locked pipeline error",
        ("OpsDocs/screenshots/deploy_error.png",),
        result_type="image",
    ),
    MultimodalBenchmarkQuery(
        "multimodal",
        "bright red circle",
        ("MediaVault/visuals/red_circle.png",),
        result_type="image",
    ),
)


@dataclass(frozen=True)
class CollectionCounts:
    text_chunks: int
    image_ocr: int
    image_visual: int
    duplicate_groups: int


@dataclass(frozen=True)
class Phase3EvaluationReport:
    results: tuple[QueryEvaluationResult, ...]
    overall: CategorySummary
    by_category: dict[str, CategorySummary]
    counts: CollectionCounts


def _load_font(size: int):
    for candidate in (
        Path("C:/Windows/Fonts/arial.ttf"),
        Path("C:/Windows/Fonts/consola.ttf"),
        Path("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"),
    ):
        if candidate.exists():
            return ImageFont.truetype(str(candidate), size=size)
    return ImageFont.load_default(size=size)


def _render_text_image(fmt: str, lines: tuple[str, ...], *, size: tuple[int, int] = (860, 260)) -> bytes:
    image = Image.new("RGB", size, color=(255, 255, 255))
    draw = ImageDraw.Draw(image)
    font = _load_font(36)
    y = 42
    for line in lines:
        draw.text((40, y), line, fill=(0, 0, 0), font=font)
        y += 72
    buf = BytesIO()
    image.save(buf, format=fmt)
    return buf.getvalue()


def _render_shape_image(kind: str, fmt: str, *, size: tuple[int, int] = (256, 256)) -> bytes:
    image = Image.new("RGB", size, color=(255, 255, 255))
    draw = ImageDraw.Draw(image)
    if kind == "red_circle":
        draw.ellipse((44, 44, size[0] - 44, size[1] - 44), fill=(225, 25, 25))
    elif kind == "blue_square":
        image = Image.new("RGB", size, color=(15, 35, 95))
        draw = ImageDraw.Draw(image)
        draw.rectangle((48, 48, size[0] - 48, size[1] - 48), fill=(35, 145, 255))
    elif kind == "green_triangle":
        draw.polygon([(size[0] // 2, 32), (32, size[1] - 32), (size[0] - 32, size[1] - 32)], fill=(25, 165, 45))
    buf = BytesIO()
    image.save(buf, format=fmt)
    return buf.getvalue()


def build_phase3_corpus(base: Path) -> tuple[Path, Path]:
    """Create the multi-format OpsDocs and MediaVault projects for Phase 3 validation."""
    ops = base / "projects" / "OpsDocs"
    media = base / "projects" / "MediaVault"
    for sub in ("docs", "specs", "scans", "screenshots", "src", "notes"):
        (ops / sub).mkdir(parents=True, exist_ok=True)
    (media / "visuals").mkdir(parents=True, exist_ok=True)

    # 1. Native multi-page PDF (with blank page 2 preserved).
    with pymupdf.open() as pdf_doc:
        pdf_doc.set_metadata({"title": "Security Policy", "author": "RecallX QA"})
        pdf_doc.new_page().insert_text((40, 60), "Overview of quarterly security governance.")
        pdf_doc.new_page()
        pdf_doc.new_page().insert_text(
            (40, 60),
            "Contingency reserve approval requires finance director signoff above 5000 USD.",
        )
        (ops / "docs" / "security_policy.pdf").write_bytes(pdf_doc.tobytes())

    # 2. Structured DOCX with heading + paragraph + table.
    docx_doc = Document()
    docx_doc.core_properties.title = "Gateway API Contract"
    docx_doc.add_heading("Error Codes", level=1)
    docx_doc.add_paragraph("Clients must honor Retry-After headers when rate limited.")
    table = docx_doc.add_table(rows=2, cols=2)
    table.cell(0, 0).text = "Code"
    table.cell(0, 1).text = "Meaning"
    table.cell(1, 0).text = "RETRY_BUDGET_EXCEEDED"
    table.cell(1, 1).text = "Retry budget exceeded rate limit window"
    docx_doc.save(ops / "specs" / "api_contract.docx")

    # 3. Mixed native + scanned-image PDF.
    with pymupdf.open() as scan_doc:
        scan_doc.set_metadata({"title": "Scanned Ledger"})
        scan_doc.new_page().insert_text((40, 60), "Cover sheet for vendor billing packet.")
        page2 = scan_doc.new_page()
        page2.insert_image(
            pymupdf.Rect(36, 36, 560, 220),
            stream=_render_text_image("PNG", ("VENDOR ACME LEDGER 8450", "TOTAL DUE NET 30")),
        )
        (ops / "scans" / "scanned_invoice.pdf").write_bytes(scan_doc.tobytes())

    # 4. OCR screenshots (.png and .webp).
    (ops / "screenshots" / "deploy_error.png").write_bytes(
        _render_text_image("PNG", ("ERR_DEPLOYMENT_LOCKED", "DEPLOYMENT LOCKED PIPELINE"))
    )
    (ops / "screenshots" / "rate_limit.webp").write_bytes(
        _render_text_image("WEBP", ("TOKEN_BUCKET_THROTTLED", "RATE LIMIT BURST 100"))
    )

    # 5. Code + Markdown notes.
    (ops / "src" / "billing.py").write_text(
        '"""Overdue invoice late-fee calculation helpers."""\n\n'
        "def calculate_late_fee_cents(principal_cents: int, days_overdue: int) -> int:\n"
        "    if days_overdue <= 0:\n"
        "        return 0\n"
        "    return int(principal_cents * 0.02)\n",
        encoding="utf-8",
    )
    (ops / "notes" / "architecture.md").write_text(
        "# Backup Strategy\n\n"
        "The database backup retention checklist enforces nightly snapshots and offsite verification.\n",
        encoding="utf-8",
    )

    # 6. Visual-only images + exact SHA-256 duplicate copy.
    red_bytes = _render_shape_image("red_circle", "PNG")
    (media / "visuals" / "red_circle.png").write_bytes(red_bytes)
    (media / "visuals" / "red_circle_copy.png").write_bytes(red_bytes)
    (media / "visuals" / "blue_square.jpg").write_bytes(_render_shape_image("blue_square", "JPEG"))
    (media / "visuals" / "green_triangle.webp").write_bytes(_render_shape_image("green_triangle", "WEBP"))

    return ops, media


def run_phase3_evaluation(
    *,
    local_files_only: bool = True,
    text_embedder=None,
    clip_embedder=None,
) -> Phase3EvaluationReport:
    """Index the Phase 3 benchmark corpus and evaluate exact_text, visual, and multimodal accuracy."""
    with TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        base = Path(tmp).resolve()
        ops, media = build_phase3_corpus(base)
        data = base / "data"

        catalog = MetadataStore(data / "catalog.sqlite3")
        keywords = KeywordChunkStore(data / "catalog.sqlite3")
        encoder = text_embedder or TextEmbedder(local_files_only=local_files_only)
        clip = clip_embedder or ClipEmbedder(local_files_only=local_files_only)

        with closing(TextChunkStore(data / "chroma")) as vectors:
            visual_store = VisualImageStore(client=vectors._client)
            assert vectors.text_collection.name == TEXT_COLLECTION
            assert vectors.image_ocr_collection.name == IMAGE_OCR_COLLECTION
            assert visual_store.collection.name == IMAGE_VISUAL_COLLECTION

            index_directory(
                ops, catalog, encoder, vectors, project="OpsDocs", keywords=keywords,
                clip_embedder=clip, visual_store=visual_store,
            )
            index_directory(
                media, catalog, encoder, vectors, project="MediaVault", keywords=keywords,
                clip_embedder=clip, visual_store=visual_store,
            )

            counts = CollectionCounts(
                text_chunks=vectors.text_count(),
                image_ocr=vectors.image_ocr_count(),
                image_visual=visual_store.count(),
                duplicate_groups=len(visual_store.find_duplicates()),
            )

            results: list[QueryEvaluationResult] = []
            for item in PHASE3_QUERIES:
                if item.category == "exact_text":
                    resp = keyword_search_files(
                        SearchRequest(
                            query=item.query,
                            limit=5,
                            project=item.project,
                            extension=item.extension,
                        ),
                        catalog,
                        keywords,
                    )
                    retrieved_items = [
                        f"{hit.project}/{Path(hit.relative_path).as_posix()}"
                        for hit in resp.results
                    ]
                    if item.expected_page_number is not None and resp.results:
                        top_page = resp.results[0].chunks[0].page_number
                        if top_page != item.expected_page_number:
                            retrieved_items = [f"WRONG_PAGE({top_page}):{retrieved_items[0]}", *retrieved_items[1:]]
                elif item.category == "visual":
                    resp = search_images(
                        VisualSearchRequest(
                            query=item.query,
                            limit=5,
                            project=item.project,
                            extension=item.extension,
                        ),
                        lambda: clip,
                        catalog,
                        visual_store,
                    )
                    retrieved_items = [
                        f"{hit.project}/{Path(hit.relative_path).as_posix()}"
                        for hit in resp.results
                    ]
                else:
                    resp = search_multimodal(
                        MultimodalSearchRequest(
                            query=item.query,
                            limit=5,
                            project=item.project,
                            extension=item.extension,
                            result_type=item.result_type,
                            collections=list(item.collections) if item.collections else None,
                        ),
                        lambda: encoder,
                        lambda: clip,
                        catalog,
                        vectors,
                        visual_store=visual_store,
                        keywords=keywords,
                    )
                    seen_files: list[str] = []
                    for hit in resp.results:
                        label = f"{hit.project}/{Path(hit.relative_path).as_posix()}"
                        if item.expected_page_number is not None and label == item.expected[0]:
                            if hit.page_number != item.expected_page_number:
                                label = f"WRONG_PAGE({hit.page_number}):{label}"
                        if label not in seen_files:
                            seen_files.append(label)
                    retrieved_items = seen_files

                retrieved = tuple(retrieved_items[:5])
                p5, r5, rr, ndcg5 = _compute_metrics(retrieved, item.expected, k=5)
                spec = EvaluationQuery(
                    category=item.category,
                    mode=item.category,
                    query=item.query,
                    expected=item.expected,
                    project=item.project,
                    extension=item.extension,
                )
                results.append(
                    QueryEvaluationResult(
                        spec=spec,
                        retrieved=retrieved,
                        precision_at_5=p5,
                        recall_at_5=r5,
                        reciprocal_rank=rr,
                        ndcg_at_5=ndcg5,
                    )
                )

    grouped: dict[str, list[QueryEvaluationResult]] = {}
    for res in results:
        grouped.setdefault(res.spec.category, []).append(res)
    by_category = {cat: _summarize(cat, items) for cat, items in grouped.items()}
    overall = _summarize("overall", results)
    return Phase3EvaluationReport(results=tuple(results), overall=overall, by_category=by_category, counts=counts)


def format_phase3_report(report: Phase3EvaluationReport) -> str:
    lines = [
        f"RecallX Phase 3 Multimodal Evaluation ({report.overall.query_count} queries)",
        (
            f"Collections -> text_chunks={report.counts.text_chunks}, "
            f"image_ocr={report.counts.image_ocr}, image_visual={report.counts.image_visual}, "
            f"duplicate_groups={report.counts.duplicate_groups}"
        ),
        f"{'Category':<12} {'Queries':>7} {'P@5':>8} {'R@5':>8} {'MRR':>8} {'NDCG@5':>8}",
        "-" * 57,
    ]
    for summary in [*report.by_category.values(), report.overall]:
        lines.append(
            f"{summary.category:<12} {summary.query_count:>7} "
            f"{summary.precision_at_5:>8.3f} {summary.recall_at_5:>8.3f} "
            f"{summary.mrr:>8.3f} {summary.ndcg_at_5:>8.3f}"
        )
    misses = [r for r in report.results if r.recall_at_5 < 1.0 or r.reciprocal_rank < 1.0]
    if misses:
        lines.append("\nSuboptimal queries:")
        for item in misses:
            lines.append(
                f"  [{item.spec.category}] {item.spec.query!r} "
                f"expected={item.spec.expected} got={item.retrieved}"
            )
    return "\n".join(lines)


if __name__ == "__main__":
    print(format_phase3_report(run_phase3_evaluation(local_files_only=True)))
