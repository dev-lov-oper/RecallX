"""Search evaluation suite measuring Precision@5, Recall@5, MRR, and NDCG@5."""

import math
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory

from .app.embeddings import TextEmbedder
from .app.indexing import index_directory
from .app.keyword_store import KeywordChunkStore
from .app.metadata import MetadataStore
from .app.search import (
    SearchRequest,
    hybrid_search,
    hybrid_search_files,
    keyword_search_files,
    search_files,
)
from .app.vector_store import TextChunkStore


@dataclass(frozen=True)
class EvaluationQuery:
    """One labeled benchmark query with expected relative file targets."""

    category: str
    mode: str
    query: str
    expected: tuple[str, ...]
    project: str | None = None
    directory: str | None = None
    extension: str | None = None
    file_category: str | None = None


CORPUS: dict[str, dict[str, str]] = {
    "AuthService": {
        "src/oauth_client.py": (
            '"""OAuth2 client with PKCE verifier and automatic token refresh."""\n\n'
            "def refresh_access_token(refresh_token: str, client_id: str, client_secret: str) -> dict:\n"
            "    payload = {'grant_type': 'refresh_token', 'refresh_token': refresh_token,\n"
            "               'client_id': client_id, 'client_secret': client_secret}\n"
            "    # Exchange refresh token before access token expiry using PKCE verification.\n"
            "    return {'access_token': 'new_token', 'expires_in': 3600, 'payload': payload}\n"
        ),
        "src/password_reset.py": (
            '"""Account recovery and forgotten password reset token helpers."""\n\n'
            "def generate_reset_token(user_email: str) -> str:\n"
            "    # Issue a one-time recovery token so users who forgot their password regain access.\n"
            "    return f'reset:{user_email}'\n\n"
            "def verify_reset_hash(token: str, expected_hash: str) -> bool:\n"
            "    return token == expected_hash\n"
        ),
        "src/session_store.py": (
            '"""Browser session signing and logout invalidation."""\n\n'
            "ALGORITHM = 'HMAC_SHA256'\n\n"
            "def revoke_user_sessions(user_id: str, active_sessions: dict[str, list[str]]) -> int:\n"
            "    # Invalidate all active browser logins when a user signs out or changes credentials.\n"
            "    removed = active_sessions.pop(user_id, [])\n"
            "    return len(removed)\n"
        ),
        "db/migrations.sql": (
            "-- Database schema for user accounts and password reset tokens\n"
            "CREATE TABLE user_accounts (\n"
            "    id INTEGER PRIMARY KEY,\n"
            "    email TEXT NOT NULL UNIQUE,\n"
            "    password_hash TEXT NOT NULL\n"
            ");\n"
            "CREATE TABLE password_reset_tokens (\n"
            "    token TEXT PRIMARY KEY,\n"
            "    user_id INTEGER NOT NULL REFERENCES user_accounts(id),\n"
            "    expires_at INTEGER NOT NULL\n"
            ");\n"
        ),
        "docs/security_runbook.md": (
            "# Security Incident Runbook\n\n"
            "If an API key is leaked or compromised during a security incident:\n"
            "1. Revoke the leaked secret immediately in the credential vault.\n"
            "2. Issue replacement credentials and inspect audit log retention entries.\n"
            "3. Notify affected service owners and verify rotation across deployments.\n"
        ),
    },
    "BillingEngine": {
        "src/invoice_calculator.ts": (
            "// Subscription proration and invoice line-item totals\n"
            "export function calculateProratedAmount(\n"
            "  monthlyPriceCents: number,\n"
            "  remainingDays: number,\n"
            "  totalDays: number,\n"
            "): number {\n"
            "  // Adjust remaining monthly charge when upgrading a plan mid-cycle.\n"
            "  return Math.round((monthlyPriceCents * remainingDays) / totalDays);\n"
            "}\n"
        ),
        "src/stripe_webhook.ts": (
            "// Verify incoming Stripe webhook signatures and enforce idempotency\n"
            "export function verifyStripeSignature(payload: string, header: string, secret: string): boolean {\n"
            "  // Prevent duplicate webhook processing using idempotency keys and retry queue.\n"
            "  return Boolean(payload && header && secret);\n"
            "}\n"
        ),
        "src/currency_converter.py": (
            '"""Multi-currency rounding and ISO-4217 conversion."""\n\n'
            "SUPPORTED_CURRENCIES = ('USD', 'EUR', 'JPY')\n\n"
            "def convert_cents_to_decimal(cents: int, currency: str = 'USD') -> str:\n"
            "    # Convert integer cents using ISO-4217 currency precision rules.\n"
            "    if currency == 'JPY':\n"
            "        return str(cents)\n"
            "    return f'{cents / 100:.2f}'\n"
        ),
        "docs/refund_policy.md": (
            "# Subscription Refund Policy\n\n"
            "Customers may request their money back within 30 days of canceling a paid subscription.\n"
            "Approved refunds issue a credit note and close open chargeback disputes.\n"
        ),
        "docs/pricing_tiers.md": (
            "# Plan Pricing Tiers\n\n"
            "Compare Starter, Pro, and Enterprise seat quotas:\n"
            "- Pro supports up to 25 seats with standard overage billing.\n"
            "- Enterprise provides unlimited seats, dedicated SLA, and custom overage rules.\n"
        ),
    },
    "DesktopSync": {
        "src/file_watcher.py": (
            '"""Debounced filesystem change monitoring for real-time index updates."""\n\n'
            "class WatchdogEventHandler:\n"
            "    def __init__(self, debounce_window_ms: int = 300):\n"
            "        # Detect disk changes in real time without flooding the background indexer.\n"
            "        self.debounce_window_ms = debounce_window_ms\n"
        ),
        "src/chunk_dedup.py": (
            '"""Incremental content digest checks for delta indexing."""\n\n'
            "import hashlib\n\n"
            "def compute_file_digest(data: bytes) -> str:\n"
            "    # Only reprocess files whose contents actually changed.\n"
            "    return hashlib.sha256(data).hexdigest()\n"
        ),
        "src/ipc_bridge.ts": (
            "// Electron preload contextBridge exposing safe search IPC channels\n"
            "export const recallxBridge = {\n"
            "  invokeSearchIndex: (query: string) => ({ channel: 'search', query }),\n"
            "  openValidatedPath: (fileId: string) => ({ channel: 'open-file', fileId }),\n"
            "};\n"
        ),
        "scripts/backup_index.sh": (
            "#!/usr/bin/env bash\n"
            "# Shell script backing up sqlite catalog and chroma vector directory\n"
            "tar -czf recallx_backup.tar.gz data/catalog.sqlite3 data/chroma\n"
            "rsync -av recallx_backup.tar.gz /mnt/backups/\n"
        ),
        "docs/architecture.md": (
            "# RecallX Desktop Architecture\n\n"
            "Local-first desktop search connecting Electron renderer isolation with a FastAPI sidecar,\n"
            "persistent ChromaDB vectors, and SQLite metadata + FTS5 keyword storage.\n"
        ),
    },
}


EVALUATION_QUERIES: tuple[EvaluationQuery, ...] = (
    # 1. Semantic search (10 queries)
    EvaluationQuery("semantic", "semantic", "I forgot my login password and need to regain access to my account", ("AuthService/src/password_reset.py",)),
    EvaluationQuery("semantic", "semantic", "How do we handle a leaked API key during a security incident?", ("AuthService/docs/security_runbook.md",)),
    EvaluationQuery("semantic", "semantic", "Invalidate all active browser logins when a user signs out", ("AuthService/src/session_store.py",)),
    EvaluationQuery("semantic", "semantic", "Can a customer get their money back after canceling a subscription?", ("BillingEngine/docs/refund_policy.md",)),
    EvaluationQuery("semantic", "semantic", "Upgrade plan mid-cycle and adjust the remaining monthly charge", ("BillingEngine/src/invoice_calculator.ts",)),
    EvaluationQuery("semantic", "semantic", "Detecting disk changes in real time without flooding the indexer", ("DesktopSync/src/file_watcher.py",)),
    EvaluationQuery("semantic", "semantic", "Only reprocess files whose contents actually changed", ("DesktopSync/src/chunk_dedup.py",)),
    EvaluationQuery("semantic", "semantic", "Safely expose backend actions to the Electron UI", ("DesktopSync/src/ipc_bridge.ts",)),
    EvaluationQuery("semantic", "semantic", "Archive and copy local vector and metadata databases", ("DesktopSync/scripts/backup_index.sh",)),
    EvaluationQuery("semantic", "semantic", "Difference between Pro and Enterprise seat allowances", ("BillingEngine/docs/pricing_tiers.md",)),

    # 2. Exact keyword search (9 queries)
    EvaluationQuery("keyword", "keyword", "refresh_access_token", ("AuthService/src/oauth_client.py",)),
    EvaluationQuery("keyword", "keyword", "verifyStripeSignature", ("BillingEngine/src/stripe_webhook.ts",)),
    EvaluationQuery("keyword", "keyword", "calculateProratedAmount", ("BillingEngine/src/invoice_calculator.ts",)),
    EvaluationQuery("keyword", "keyword", "WatchdogEventHandler", ("DesktopSync/src/file_watcher.py",)),
    EvaluationQuery("keyword", "keyword", "HMAC_SHA256", ("AuthService/src/session_store.py",)),
    EvaluationQuery("keyword", "keyword", "ISO-4217", ("BillingEngine/src/currency_converter.py",)),
    EvaluationQuery("keyword", "keyword", "security_runbook.md", ("AuthService/docs/security_runbook.md",)),
    EvaluationQuery("keyword", "keyword", "migrations.sql", ("AuthService/db/migrations.sql",)),
    EvaluationQuery("keyword", "keyword", "contextBridge", ("DesktopSync/src/ipc_bridge.ts",)),
    EvaluationQuery("keyword", "keyword", "StripeSignature", ("BillingEngine/src/stripe_webhook.ts",)),
    EvaluationQuery("keyword", "keyword", "Prorated", ("BillingEngine/src/invoice_calculator.ts",)),
    EvaluationQuery("keyword", "keyword", "backup", ("DesktopSync/scripts/backup_index.sh",)),
    EvaluationQuery("keyword", "keyword", "password", ("AuthService/src/password_reset.py", "AuthService/db/migrations.sql")),

    # 3. Code search (9 queries)
    EvaluationQuery("code", "hybrid", "function that verifies webhook payload signature and prevents duplicate processing", ("BillingEngine/src/stripe_webhook.ts",), file_category="source"),
    EvaluationQuery("code", "hybrid", "SQL schema for user accounts and password reset tokens", ("AuthService/db/migrations.sql",), extension=".sql"),
    EvaluationQuery("code", "hybrid", "TypeScript helper for prorated subscription invoice amounts", ("BillingEngine/src/invoice_calculator.ts",), extension=".ts"),
    EvaluationQuery("code", "hybrid", "Python function converting currency cents using ISO codes", ("BillingEngine/src/currency_converter.py",), extension=".py"),
    EvaluationQuery("code", "keyword", "compute_file_digest", ("DesktopSync/src/chunk_dedup.py",), file_category="source"),
    EvaluationQuery("code", "keyword", "debounce_window_ms", ("DesktopSync/src/file_watcher.py",), extension=".py"),
    EvaluationQuery("code", "keyword", "invokeSearchIndex", ("DesktopSync/src/ipc_bridge.ts",), extension=".ts"),
    EvaluationQuery("code", "keyword", "generate_reset_token", ("AuthService/src/password_reset.py",), extension=".py"),
    EvaluationQuery("code", "hybrid", "shell script backing up sqlite and chroma", ("DesktopSync/scripts/backup_index.sh",), extension=".sh"),

    # 4. Project and metadata filtered search (8 queries)
    EvaluationQuery("filtered", "hybrid", "token", ("AuthService/src/oauth_client.py", "AuthService/src/password_reset.py"), project="AuthService", extension=".py"),
    EvaluationQuery("filtered", "hybrid", "token", ("AuthService/db/migrations.sql",), project="AuthService", directory="db"),
    EvaluationQuery("filtered", "hybrid", "billing", ("BillingEngine/docs/pricing_tiers.md",), project="BillingEngine", file_category="text"),
    EvaluationQuery("filtered", "hybrid", "debounce OR digest", ("DesktopSync/src/file_watcher.py", "DesktopSync/src/chunk_dedup.py"), project="DesktopSync", file_category="source"),
    EvaluationQuery("filtered", "hybrid", "signature", ("BillingEngine/src/stripe_webhook.ts",), project="BillingEngine"),
    EvaluationQuery("filtered", "hybrid", "architecture", ("DesktopSync/docs/architecture.md",), project="DesktopSync", directory="docs"),
    EvaluationQuery("filtered", "hybrid", "audit", ("AuthService/docs/security_runbook.md",), project="AuthService", extension=".md"),
    EvaluationQuery("filtered", "hybrid", "OAuth2 PKCE", ("AuthService/src/oauth_client.py",), project="AuthService"),
)


@dataclass(frozen=True)
class QueryEvaluationResult:
    spec: EvaluationQuery
    retrieved: tuple[str, ...]
    precision_at_5: float
    recall_at_5: float
    reciprocal_rank: float
    ndcg_at_5: float


@dataclass(frozen=True)
class CategorySummary:
    category: str
    query_count: int
    precision_at_5: float
    recall_at_5: float
    mrr: float
    ndcg_at_5: float


@dataclass(frozen=True)
class EvaluationReport:
    results: tuple[QueryEvaluationResult, ...]
    overall: CategorySummary
    by_category: dict[str, CategorySummary]


def _compute_metrics(retrieved: tuple[str, ...], expected: tuple[str, ...], k: int = 5) -> tuple[float, float, float, float]:
    top_k = retrieved[:k]
    expected_set = set(expected)
    hits = [1 if item in expected_set else 0 for item in top_k]
    precision = sum(hits) / len(top_k) if top_k else 0.0
    recall = sum(hits) / len(expected_set) if expected_set else 0.0
    rr = 0.0
    for rank, hit in enumerate(hits, 1):
        if hit:
            rr = 1.0 / rank
            break
    dcg = sum(hit / math.log2(rank + 1) for rank, hit in enumerate(hits, 1))
    ideal_hits = [1] * min(len(expected_set), k)
    idcg = sum(hit / math.log2(rank + 1) for rank, hit in enumerate(ideal_hits, 1))
    ndcg = dcg / idcg if idcg > 0 else 0.0
    return precision, recall, rr, ndcg


def _summarize(category: str, items: list[QueryEvaluationResult]) -> CategorySummary:
    n = len(items)
    return CategorySummary(
        category=category,
        query_count=n,
        precision_at_5=sum(r.precision_at_5 for r in items) / n,
        recall_at_5=sum(r.recall_at_5 for r in items) / n,
        mrr=sum(r.reciprocal_rank for r in items) / n,
        ndcg_at_5=sum(r.ndcg_at_5 for r in items) / n,
    )


def run_evaluation(*, local_files_only: bool = True) -> EvaluationReport:
    """Index the multi-project benchmark corpus and evaluate all 36 queries."""
    with TemporaryDirectory() as tmp:
        base = Path(tmp).resolve()
        data = base / "data"
        catalog = MetadataStore(data / "catalog.sqlite3")
        keywords = KeywordChunkStore(data / "catalog.sqlite3")
        embedder = TextEmbedder(local_files_only=local_files_only)

        with closing(TextChunkStore(data / "chroma")) as vectors:
            for project_name, files in CORPUS.items():
                root = base / "projects" / project_name
                for rel_path, content in files.items():
                    full_path = root / rel_path
                    full_path.parent.mkdir(parents=True, exist_ok=True)
                    full_path.write_text(content, encoding="utf-8")
                index_directory(root, catalog, embedder, vectors, project=project_name, keywords=keywords)

            results: list[QueryEvaluationResult] = []
            for spec in EVALUATION_QUERIES:
                request = SearchRequest(
                    query=spec.query,
                    limit=5,
                    project=spec.project,
                    directory=spec.directory,
                    extension=spec.extension,
                    category=spec.file_category,
                )
                if spec.mode == "semantic":
                    response = search_files(request, lambda: embedder, catalog, vectors)
                elif spec.mode == "keyword":
                    response = keyword_search_files(request, catalog, keywords)
                else:
                    response = hybrid_search_files(request, lambda: embedder, catalog, vectors, keywords)

                retrieved = tuple(
                    f"{hit.project}/{Path(hit.relative_path).as_posix()}"
                    for hit in response.results
                )
                p5, r5, rr, ndcg5 = _compute_metrics(retrieved, spec.expected, k=5)
                results.append(QueryEvaluationResult(
                    spec=spec,
                    retrieved=retrieved,
                    precision_at_5=p5,
                    recall_at_5=r5,
                    reciprocal_rank=rr,
                    ndcg_at_5=ndcg5,
                ))

    grouped: dict[str, list[QueryEvaluationResult]] = {}
    for item in results:
        grouped.setdefault(item.spec.category, []).append(item)
    by_category = {cat: _summarize(cat, items) for cat, items in grouped.items()}
    overall = _summarize("overall", results)
    return EvaluationReport(results=tuple(results), overall=overall, by_category=by_category)


def format_report(report: EvaluationReport) -> str:
    lines = [
        f"RecallX Search Evaluation ({report.overall.query_count} queries)",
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
                f"  [{item.spec.category}/{item.spec.mode}] {item.spec.query!r} "
                f"expected={item.spec.expected} got={item.retrieved}"
            )
    return "\n".join(lines)


def compare_semantic_vs_hybrid(*, local_files_only: bool = True) -> dict[str, EvaluationReport]:
    """Run all 40 benchmark queries through semantic-only, hybrid RRF, and hybrid weighted_score."""
    with TemporaryDirectory() as tmp:
        base = Path(tmp).resolve()
        data = base / "data"
        catalog = MetadataStore(data / "catalog.sqlite3")
        keywords = KeywordChunkStore(data / "catalog.sqlite3")
        embedder = TextEmbedder(local_files_only=local_files_only)

        with closing(TextChunkStore(data / "chroma")) as vectors:
            for project_name, files in CORPUS.items():
                root = base / "projects" / project_name
                for rel_path, content in files.items():
                    full_path = root / rel_path
                    full_path.parent.mkdir(parents=True, exist_ok=True)
                    full_path.write_text(content, encoding="utf-8")
                index_directory(root, catalog, embedder, vectors, project=project_name, keywords=keywords)

            strategies = {
                "semantic_only": lambda req: search_files(req, lambda: embedder, catalog, vectors),
                "hybrid_rrf": lambda req: hybrid_search_files(req, lambda: embedder, catalog, vectors, keywords),
                "hybrid_weighted": lambda req: hybrid_search_files(
                    req.model_copy(update={"fusion_strategy": "weighted_score"}),
                    lambda: embedder, catalog, vectors, keywords,
                ),
            }
            reports: dict[str, EvaluationReport] = {}
            for name, runner in strategies.items():
                results: list[QueryEvaluationResult] = []
                for spec in EVALUATION_QUERIES:
                    request = SearchRequest(
                        query=spec.query,
                        limit=5,
                        project=spec.project,
                        directory=spec.directory,
                        extension=spec.extension,
                        category=spec.file_category,
                    )
                    response = runner(request)
                    retrieved = tuple(
                        f"{hit.project}/{Path(hit.relative_path).as_posix()}"
                        for hit in response.results
                    )
                    p5, r5, rr, ndcg5 = _compute_metrics(retrieved, spec.expected, k=5)
                    results.append(QueryEvaluationResult(
                        spec=spec,
                        retrieved=retrieved,
                        precision_at_5=p5,
                        recall_at_5=r5,
                        reciprocal_rank=rr,
                        ndcg_at_5=ndcg5,
                    ))
                grouped: dict[str, list[QueryEvaluationResult]] = {}
                for item in results:
                    grouped.setdefault(item.spec.category, []).append(item)
                by_category = {cat: _summarize(cat, items) for cat, items in grouped.items()}
                reports[name] = EvaluationReport(
                    results=tuple(results),
                    overall=_summarize("overall", results),
                    by_category=by_category,
                )
            return reports


def format_comparison_report(reports: dict[str, EvaluationReport]) -> str:
    lines = [
        "Semantic-Only vs Hybrid Search Comparison (40 queries)",
        f"{'Mode':<18} {'Category':<10} {'P@5':>8} {'R@5':>8} {'MRR':>8} {'NDCG@5':>8}",
        "-" * 65,
    ]
    for mode_name, report in reports.items():
        for summary in [*report.by_category.values(), report.overall]:
            lines.append(
                f"{mode_name:<18} {summary.category:<10} "
                f"{summary.precision_at_5:>8.3f} {summary.recall_at_5:>8.3f} "
                f"{summary.mrr:>8.3f} {summary.ndcg_at_5:>8.3f}"
            )
    return "\n".join(lines)


RANKING_CORPUS: dict[str, dict[str, str]] = {
    "CoreDocs": {
        "architecture_overview.md": (
            "# Event-Driven Microservice Architecture\n\n"
            "RecallX uses an event-driven microservice architecture with asynchronous message queues "
            "and decoupled indexing workers for scalable retrieval."
        ),
        "backups/architecture_copy1.md": (
            "# Event-Driven Microservice Architecture\n\n"
            "RecallX uses an event-driven microservice architecture with asynchronous message queues "
            "and decoupled indexing workers for scalable retrieval."
        ),
        "backups/architecture_copy2.md": (
            "# Event-Driven Microservice Architecture\n\n"
            "RecallX uses an event-driven microservice architecture with asynchronous message queues "
            "and decoupled indexing workers for scalable retrieval."
        ),
        "archive/architecture_old.md": (
            "# Event-Driven Microservice Architecture\n\n"
            "RecallX uses an event-driven microservice architecture with asynchronous message queues "
            "and decoupled indexing workers for scalable retrieval."
        ),
        "service_boundaries.md": (
            "# Service Boundaries\n\n"
            "Each microservice owns its domain storage, API contracts, and health checks."
        ),
        "meeting_notes.md": (
            "Weekly sync: we discussed database migration timing for Q3.\n"
            + ("filler line about sprint velocity and standup notes.\n" * 35)
            + "Action item: review database migration checklist before Friday.\n"
            + ("more unrelated retrospective discussion about deployment windows.\n" * 35)
            + "Follow-up: confirm database migration rollback owner.\n"
        ),
        "schema_migration.sql": (
            "-- Idempotent schema change script\n"
            "ALTER TABLE files ADD COLUMN duplicate_of TEXT;\n"
            "CREATE INDEX IF NOT EXISTS idx_files_sha256 ON files(sha256);\n"
        ),
    },
    "AppRepo": {
        "docs/changelog.md": (
            "# Release Notes\n\n"
            "- Updated stripe webhook verification and stripe webhook retry logging.\n"
            "- Improved oauth refresh error messages and oauth refresh diagnostics.\n"
            "- Documented rate limiter defaults and retry policy guidelines.\n"
        ),
        "src/stripe_webhook.py": (
            "def handle_event(payload: bytes, signature: str) -> bool:\n"
            "    return bool(payload and signature)\n"
        ),
        "src/oauth_refresh.py": (
            "def rotate_credentials(token: str) -> str:\n"
            "    return f'rotated:{token}'\n"
        ),
        "src/rate_limiter.py": (
            "def allow_request(bucket_tokens: int, cost: int = 1) -> bool:\n"
            "    return bucket_tokens >= cost\n"
        ),
        "src/retry_policy.py": (
            "def next_backoff_seconds(attempt: int, base: float = 0.5) -> float:\n"
            "    return base * (2 ** attempt)\n"
        ),
        "docs/api_faq.md": (
            "# API FAQ\n\n"
            "Q: How does the rate limiter work? A: Requests are throttled per API key.\n"
            "Q: What is the retry policy? A: Clients use exponential backoff.\n"
        ),
    },
}

RANKING_QUERIES: tuple[EvaluationQuery, ...] = (
    # Diversity & duplicate suppression queries
    EvaluationQuery(
        "diversity",
        "hybrid",
        "microservice architecture",
        ("CoreDocs/architecture_overview.md", "CoreDocs/service_boundaries.md"),
        project="CoreDocs",
    ),
    EvaluationQuery(
        "diversity",
        "hybrid",
        "database migration",
        ("CoreDocs/schema_migration.sql",),
        project="CoreDocs",
    ),
    # Metadata / filename relevance queries
    EvaluationQuery(
        "metadata",
        "hybrid",
        "stripe webhook",
        ("AppRepo/src/stripe_webhook.py",),
        project="AppRepo",
    ),
    EvaluationQuery(
        "metadata",
        "hybrid",
        "oauth refresh",
        ("AppRepo/src/oauth_refresh.py",),
        project="AppRepo",
    ),
    EvaluationQuery(
        "metadata",
        "hybrid",
        "rate limiter",
        ("AppRepo/src/rate_limiter.py",),
        project="AppRepo",
    ),
    EvaluationQuery(
        "metadata",
        "hybrid",
        "retry policy",
        ("AppRepo/src/retry_policy.py",),
        project="AppRepo",
    ),
    # Threshold & precision queries
    EvaluationQuery(
        "threshold",
        "hybrid",
        "exponential backoff",
        ("AppRepo/docs/api_faq.md",),
        project="AppRepo",
    ),
    EvaluationQuery(
        "threshold",
        "hybrid",
        "idempotent schema index",
        ("CoreDocs/schema_migration.sql",),
        project="CoreDocs",
    ),
)


def compare_ranking_before_after(*, local_files_only: bool = True) -> dict[str, EvaluationReport]:
    """Evaluate baseline vs improved ranking (metadata, diversity, duplicate suppression, thresholds)."""
    embedder = TextEmbedder(local_files_only=local_files_only)
    with TemporaryDirectory() as tmp:
        base = Path(tmp).resolve()
        catalog = MetadataStore(base / "catalog.sqlite3")
        keywords = KeywordChunkStore(base / "catalog.sqlite3")
        with closing(TextChunkStore(base / "chroma")) as vectors:
            for project_name, files in RANKING_CORPUS.items():
                proj_dir = base / "corpus" / project_name
                for rel_path, content in files.items():
                    target = proj_dir / rel_path
                    target.parent.mkdir(parents=True, exist_ok=True)
                    target.write_text(content, encoding="utf-8")
                index_directory(
                    proj_dir,
                    catalog,
                    embedder,
                    vectors,
                    project=project_name,
                    keywords=keywords,
                )

            configs = {
                "before_baseline": dict(
                    metadata_weight=0.0,
                    diversity_penalty=0.0,
                    suppress_duplicates=False,
                    min_score=None,
                ),
                "after_improved": dict(
                    metadata_weight=0.35,
                    diversity_penalty=0.35,
                    suppress_duplicates=True,
                    min_score=0.22,
                ),
            }

            reports: dict[str, EvaluationReport] = {}
            for name, params in configs.items():
                results: list[QueryEvaluationResult] = []
                for spec in RANKING_QUERIES:
                    request = SearchRequest(
                        query=spec.query,
                        limit=5,
                        project=spec.project,
                        fusion_strategy="weighted_score",
                        semantic_weight=0.6,
                        keyword_weight=0.4,
                        **params,
                    )
                    response = hybrid_search(request, lambda: embedder, catalog, vectors, keywords)
                    retrieved = tuple(
                        f"{hit.project}/{Path(hit.relative_path).as_posix()}"
                        for hit in response.results
                    )
                    p5, r5, rr, ndcg5 = _compute_metrics(retrieved, spec.expected, k=5)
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
                for item in results:
                    grouped.setdefault(item.spec.category, []).append(item)
                by_category = {cat: _summarize(cat, items) for cat, items in grouped.items()}
                reports[name] = EvaluationReport(
                    results=tuple(results),
                    overall=_summarize("overall", results),
                    by_category=by_category,
                )
            return reports


def format_ranking_comparison(reports: dict[str, EvaluationReport]) -> str:
    lines = [
        f"Ranking Before vs After Comparison ({len(RANKING_QUERIES)} queries)",
        f"{'Config':<18} {'Category':<10} {'P@5':>8} {'R@5':>8} {'MRR':>8} {'NDCG@5':>8}",
        "-" * 65,
    ]
    for config_name, report in reports.items():
        for summary in [*report.by_category.values(), report.overall]:
            lines.append(
                f"{config_name:<18} {summary.category:<10} "
                f"{summary.precision_at_5:>8.3f} {summary.recall_at_5:>8.3f} "
                f"{summary.mrr:>8.3f} {summary.ndcg_at_5:>8.3f}"
            )
    return "\n".join(lines)


if __name__ == "__main__":
    print(format_report(run_evaluation(local_files_only=True)))
    print()
    print(format_comparison_report(compare_semantic_vs_hybrid(local_files_only=True)))
    print()
    print(format_ranking_comparison(compare_ranking_before_after(local_files_only=True)))
