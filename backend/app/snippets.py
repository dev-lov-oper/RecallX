"""Contextual snippet extraction and term highlighting for RecallX search results."""

import re
from dataclasses import dataclass

_TOKEN_RE = re.compile(r"[A-Za-z0-9_]+")
_STOP_WORDS = frozenset({
    "a", "an", "and", "are", "as", "at", "be", "by", "for", "from", "how", "i",
    "in", "is", "it", "my", "of", "on", "or", "that", "the", "this", "to",
    "via", "was", "what", "when", "where", "which", "who", "with",
})


@dataclass(frozen=True)
class SnippetConfig:
    """Configuration for contextual snippet windowing and term highlighting."""

    max_length: int = 320
    context_padding: int = 120
    highlight_prefix: str = "<mark>"
    highlight_suffix: str = "</mark>"
    ellipsis: str = "..."

    def __post_init__(self) -> None:
        if type(self.max_length) is not int or self.max_length < 1:
            raise ValueError("max_length must be a positive integer")
        if type(self.context_padding) is not int or self.context_padding < 0:
            raise ValueError("context_padding must be a non-negative integer")
        for name, value in (
            ("highlight_prefix", self.highlight_prefix),
            ("highlight_suffix", self.highlight_suffix),
            ("ellipsis", self.ellipsis),
        ):
            if not isinstance(value, str):
                raise ValueError(f"{name} must be a string")


@dataclass(frozen=True)
class SnippetHighlight:
    """Zero-based character span of a matched query term within a snippet."""

    start: int
    end: int
    text: str


@dataclass(frozen=True)
class ContextualSnippet:
    """Extracted snippet text, highlighted representation, and file offsets."""

    text: str
    highlighted_text: str
    highlights: tuple[SnippetHighlight, ...]
    start_char: int
    end_char: int


def extract_query_terms(query: str) -> tuple[str, ...]:
    """Extract normalized search terms from a natural-language or code query."""
    tokens = [token.casefold() for token in _TOKEN_RE.findall(query)]
    if not tokens:
        return ()
    meaningful = [token for token in tokens if len(token) > 1 and token not in _STOP_WORDS]
    candidates = meaningful or [token for token in tokens if len(token) > 1] or tokens
    seen: set[str] = set()
    ordered: list[str] = []
    for token in candidates:
        if token not in seen:
            seen.add(token)
            ordered.append(token)
    return tuple(ordered)


def _is_word_char(ch: str) -> bool:
    return ch.isalnum()


def _find_term_matches(text: str, terms: tuple[str, ...]) -> list[tuple[int, int, str, float]]:
    if not text or not terms:
        return []
    pattern = re.compile("|".join(re.escape(term) for term in sorted(terms, key=len, reverse=True)), re.IGNORECASE)
    matches: list[tuple[int, int, str, float]] = []
    for match in pattern.finditer(text):
        start, end = match.span()
        left_boundary = start == 0 or not _is_word_char(text[start - 1])
        right_boundary = end == len(text) or not _is_word_char(text[end])
        if (end - start) <= 2 and not (left_boundary and right_boundary):
            continue
        weight = 2.0 if (left_boundary and right_boundary) else 1.0
        matches.append((start, end, match.group(0).casefold(), weight))
    return matches


def _window_for_span(text_len: int, start: int, end: int, config: SnippetConfig) -> int:
    span_len = end - start
    padding = min(config.context_padding, max(0, (config.max_length - span_len) // 2))
    return max(0, min(text_len - config.max_length, start - padding))


def _select_window(text: str, matches: list[tuple[int, int, str, float]], config: SnippetConfig) -> tuple[int, int]:
    if len(text) <= config.max_length:
        return 0, len(text)
    if not matches:
        return 0, config.max_length

    best_score = (-1, -1.0, 0)
    best_span = (matches[0][0], matches[0][1])
    for anchor_start, anchor_end, _, _ in matches:
        w_start = _window_for_span(len(text), anchor_start, anchor_end, config)
        w_end = w_start + config.max_length
        seen_terms: set[str] = set()
        total_weight = 0.0
        for m_start, m_end, term, weight in matches:
            if m_start >= w_start and m_end <= w_end:
                seen_terms.add(term)
                total_weight += weight
        candidate_score = (len(seen_terms), total_weight, -anchor_start)
        if candidate_score > best_score:
            best_score = candidate_score
            best_span = (anchor_start, anchor_end)

    margin = min(60, config.max_length // 4)
    if best_span[1] <= config.max_length - margin:
        return 0, config.max_length

    window_start = _window_for_span(len(text), best_span[0], best_span[1], config)
    if window_start > 0 and not text[window_start - 1].isspace() and not text[window_start].isspace():
        boundary = next((i for i in range(window_start, best_span[0]) if text[i].isspace()), -1)
        if boundary != -1:
            while boundary < best_span[0] and text[boundary].isspace():
                boundary += 1
            if boundary < best_span[0]:
                window_start = boundary

    window_end = min(len(text), window_start + config.max_length)
    if window_start > 0 and window_end < len(text) and not text[window_end - 1].isspace() and not text[window_end].isspace():
        last_match_end = max((m[1] for m in matches if m[0] >= window_start and m[1] <= window_end), default=best_span[1])
        min_end = max(last_match_end, window_start + config.max_length // 2)
        for idx in range(window_end - 1, min_end - 1, -1):
            if text[idx].isspace():
                while idx > min_end and text[idx - 1].isspace():
                    idx -= 1
                window_end = idx
                break
    return window_start, window_end


def _merge_highlights(snippet: str, matches: list[tuple[int, int, str, float]],
                      window_start: int, window_end: int) -> tuple[SnippetHighlight, ...]:
    spans: list[list[int]] = []
    for m_start, m_end, _, _ in matches:
        if m_end <= window_start or m_start >= window_end:
            continue
        rel_start = max(0, m_start - window_start)
        rel_end = min(window_end - window_start, m_end - window_start)
        if spans and rel_start <= spans[-1][1]:
            spans[-1][1] = max(spans[-1][1], rel_end)
        else:
            spans.append([rel_start, rel_end])
    return tuple(SnippetHighlight(start, end, snippet[start:end]) for start, end in spans)


def _render_highlighted(snippet: str, highlights: tuple[SnippetHighlight, ...],
                        has_prefix: bool, has_suffix: bool, config: SnippetConfig) -> str:
    parts: list[str] = [config.ellipsis] if has_prefix and config.ellipsis else []
    cursor = 0
    for span in highlights:
        if span.start > cursor:
            parts.append(snippet[cursor:span.start])
        parts.append(f"{config.highlight_prefix}{snippet[span.start:span.end]}{config.highlight_suffix}")
        cursor = span.end
    if cursor < len(snippet):
        parts.append(snippet[cursor:])
    if has_suffix and config.ellipsis:
        parts.append(config.ellipsis)
    return "".join(parts)


def generate_snippet(text: str, query: str, *, base_char: int = 0,
                     config: SnippetConfig | None = None) -> ContextualSnippet:
    """Extract a contextual window from chunk text and highlight matching query terms."""
    cfg = config or SnippetConfig()
    terms = extract_query_terms(query)
    matches = _find_term_matches(text, terms)
    window_start, window_end = _select_window(text, matches, cfg)
    snippet = text[window_start:window_end]
    highlights = _merge_highlights(snippet, matches, window_start, window_end)
    highlighted = _render_highlighted(
        snippet, highlights, has_prefix=window_start > 0, has_suffix=window_end < len(text), config=cfg
    )
    return ContextualSnippet(
        text=snippet,
        highlighted_text=highlighted,
        highlights=highlights,
        start_char=base_char + window_start,
        end_char=base_char + window_end,
    )
