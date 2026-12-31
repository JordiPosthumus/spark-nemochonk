# SPDX-License-Identifier: Apache-2.0
"""Strict, dependency-free Prometheus text exposition parser.

Used by the pressure observer and the benchmark drain proof.  It intentionally
does not use ``startswith``/``rsplit`` shortcuts: label values may contain
spaces, braces, commas or escaped quotes, metrics may carry optional
timestamps, and malformed/duplicate/missing series must be surfaced rather than
silently skipped.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import re
from typing import Any, Iterable

_NAME_RE = re.compile(r"[a-zA-Z_:][a-zA-Z0-9_:]*")
_VALUE_RE = re.compile(
    r"[+-]?(?:(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?|nan|inf|infinity)",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class PrometheusSample:
    name: str
    labels: dict[str, str]
    value: float
    timestamp_ms: float | None
    raw: str


@dataclass
class ParseResult:
    samples: list[PrometheusSample]
    errors: list[dict[str, Any]]

    def series(
        self,
        name: str,
        labels: dict[str, str] | None = None,
        *,
        exact_labels: bool = True,
    ) -> list[PrometheusSample]:
        """Return samples whose metric name matches; optionally filter labels."""
        matched = [s for s in self.samples if s.name == name]
        if labels is None:
            return matched
        if exact_labels:
            return [s for s in matched if s.labels == labels]
        return [
            s
            for s in matched
            if all(s.labels.get(k) == v for k, v in labels.items())
        ]


def _skip_ws(line: str, pos: int) -> int:
    n = len(line)
    while pos < n and line[pos] in " \t":
        pos += 1
    return pos


def _parse_labels(line: str, pos: int) -> tuple[dict[str, str], int]:
    """Parse ``{...}`` starting at ``pos`` (which must point at ``{``)."""
    if line[pos] != "{":
        raise ValueError("expected '{'")
    pos += 1
    labels: dict[str, str] = {}
    n = len(line)
    pos = _skip_ws(line, pos)
    if pos < n and line[pos] == "}":
        return labels, pos + 1
    while True:
        pos = _skip_ws(line, pos)
        m = _NAME_RE.match(line, pos)
        if m is None:
            raise ValueError("expected label name")
        key = m.group(0)
        pos = m.end()
        pos = _skip_ws(line, pos)
        if pos >= n or line[pos] != "=":
            raise ValueError("expected '=' after label name")
        pos += 1
        pos = _skip_ws(line, pos)
        if pos >= n or line[pos] != '"':
            raise ValueError("expected quote for label value")
        pos += 1
        chars: list[str] = []
        closed = False
        while pos < n:
            ch = line[pos]
            if ch == "\\":
                pos += 1
                if pos >= n:
                    raise ValueError("dangling escape in label value")
                esc = line[pos]
                if esc == "n":
                    chars.append("\n")
                elif esc == "t":
                    chars.append("\t")
                elif esc == "r":
                    chars.append("\r")
                elif esc in ('"', "\\"):
                    chars.append(esc)
                else:
                    # Prometheus label escaping only defines \\, \", \n.  Keep
                    # unknown escapes literal rather than silently corrupting.
                    chars.append("\\")
                    chars.append(esc)
                pos += 1
                continue
            if ch == '"':
                closed = True
                pos += 1
                break
            chars.append(ch)
            pos += 1
        if not closed:
            raise ValueError("unterminated label value")
        if key in labels:
            raise ValueError(f"duplicate label {key!r}")
        labels[key] = "".join(chars)
        pos = _skip_ws(line, pos)
        if pos >= n:
            raise ValueError("unterminated labels")
        if line[pos] == ",":
            pos += 1
            pos = _skip_ws(line, pos)
            if pos < n and line[pos] == "}":
                # Trailing comma: be strict; Prometheus exposition does not
                # permit it.  Surfacing malformed output is preferred.
                raise ValueError("trailing comma in labels")
            continue
        if line[pos] == "}":
            return labels, pos + 1
        raise ValueError("expected ',' or '}' in labels")


def _parse_float(token: str) -> float:
    if not _VALUE_RE.fullmatch(token):
        raise ValueError(f"invalid float {token!r}")
    return float(token)


def parse_prometheus_text(text: str, *, max_errors: int = 200) -> ParseResult:
    """Parse Prometheus text exposition format into samples and errors."""
    samples: list[PrometheusSample] = []
    errors: list[dict[str, Any]] = []
    for lineno, raw_line in enumerate(text.splitlines(), start=1):
        line = raw_line.strip()
        if not line:
            continue
        if line.startswith("#"):
            continue
        try:
            pos = 0
            m = _NAME_RE.match(line, pos)
            if m is None:
                raise ValueError("expected metric name")
            name = m.group(0)
            pos = m.end()
            labels: dict[str, str] = {}
            pos = _skip_ws(line, pos)
            if pos < len(line) and line[pos] == "{":
                labels, pos = _parse_labels(line, pos)
                pos = _skip_ws(line, pos)
            if pos >= len(line):
                raise ValueError("missing sample value")
            # Value token ends at whitespace or end of line.
            end = pos
            while end < len(line) and line[end] not in " \t":
                end += 1
            value = _parse_float(line[pos:end])
            pos = _skip_ws(line, end)
            timestamp: float | None = None
            if pos < len(line):
                end = pos
                while end < len(line) and line[end] not in " \t":
                    end += 1
                tok = line[pos:end]
                if not re.fullmatch(r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?", tok):
                    raise ValueError(f"invalid timestamp {tok!r}")
                timestamp = float(tok)
                pos = _skip_ws(line, end)
                if pos < len(line):
                    raise ValueError("trailing tokens after sample")
            samples.append(
                PrometheusSample(
                    name=name,
                    labels=labels,
                    value=value,
                    timestamp_ms=timestamp,
                    raw=raw_line,
                )
            )
        except Exception as exc:  # noqa: BLE001 - report all malformed lines
            if len(errors) < max_errors:
                errors.append({"line": lineno, "error": str(exc), "raw": raw_line})
    return ParseResult(samples=samples, errors=errors)


def finite_nonnegative(samples: Iterable[PrometheusSample]) -> bool:
    return all(math.isfinite(s.value) and s.value >= 0 for s in samples)


__all__ = [
    "ParseResult",
    "PrometheusSample",
    "finite_nonnegative",
    "parse_prometheus_text",
]
