"""Parsing and streaming state-machine splitter for leading `<evidence_check>` JSON blocks."""

from __future__ import annotations

import json
import re
from typing import Any

EVIDENCE_OPEN_TAG = "<evidence_check>"
EVIDENCE_CLOSE_TAG = "</evidence_check>"
MAX_EVIDENCE_BLOCK_CHARS = 3200


def parse_evidence_response(raw_text: str) -> tuple[dict[str, Any] | None, str, str | None]:
    """Extract optional leading <evidence_check>...</evidence_check> JSON block and return clean answer Markdown."""
    text = (raw_text or "").strip()
    if not text:
        return None, "", None

    open_idx = text.find(EVIDENCE_OPEN_TAG)
    if open_idx < 0 or open_idx > 40:
        return None, text, None

    close_idx = text.find(EVIDENCE_CLOSE_TAG, open_idx + len(EVIDENCE_OPEN_TAG))
    if close_idx < 0:
        # Unclosed block: do not leak raw XML/JSON to end user if trailing body exists; otherwise keep raw safely
        return None, text, "unclosed_evidence_block"

    inner = text[open_idx + len(EVIDENCE_OPEN_TAG) : close_idx].strip()
    body = (text[:open_idx] + text[close_idx + len(EVIDENCE_CLOSE_TAG) :]).strip()

    # Strip optional fenced code wrapper ```json ... ```
    inner_clean = re.sub(r"^```(?:json)?\s*|\s*```$", "", inner, flags=re.IGNORECASE).strip()
    m = re.search(r"\{.*\}", inner_clean, re.DOTALL)
    if not m:
        return None, body, "missing_json_object"

    try:
        parsed = json.loads(m.group(0))
    except Exception as exc:
        return None, body, f"json_decode_error:{type(exc).__name__}"

    if not isinstance(parsed, dict):
        return None, body, "non_object_json"
    return parsed, body, None


class EvidenceStreamSplitter:
    """State-machine splitter that buffers only a leading <evidence_check> block before streaming Markdown.

    Falls back immediately to pass-through streaming if output does not begin with <evidence_check>,
    so responses without the block incur zero extra buffering latency.
    """

    def __init__(self, max_block_chars: int = MAX_EVIDENCE_BLOCK_CHARS) -> None:
        self._max_block_chars = max_block_chars
        self._state: str = "detecting"  # detecting | collecting | streaming
        self._buf: str = ""
        self._body_started: bool = False
        self.evidence_obj: dict[str, Any] | None = None
        self.parse_error: str | None = None
        self.block_completed: bool = False
        self.body_chunks: list[str] = []

    def _emit_body(self, text: str) -> list[str]:
        if not self._body_started:
            text = text.lstrip("\r\n")
            if not text:
                return []
            self._body_started = True
        if not text:
            return []
        self.body_chunks.append(text)
        return [text]

    def feed(self, piece: str) -> list[str]:
        if not piece:
            return []

        if self._state == "streaming":
            return self._emit_body(piece)

        self._buf += piece

        if self._state == "detecting":
            stripped = self._buf.lstrip()
            if not stripped:
                return []
            if EVIDENCE_OPEN_TAG.startswith(stripped):
                # Still potentially receiving "<evidence_check>"
                if stripped == EVIDENCE_OPEN_TAG:
                    self._state = "collecting"
                return []
            if stripped.startswith(EVIDENCE_OPEN_TAG):
                self._state = "collecting"
                # Fall through to check if close tag already arrived in same chunk
            else:
                # Output is plain Markdown / refusal without <evidence_check>; flush immediately
                self._state = "streaming"
                out = self._buf
                self._buf = ""
                return self._emit_body(out)

        if self._state == "collecting":
            close_idx = self._buf.find(EVIDENCE_CLOSE_TAG)
            if close_idx >= 0:
                raw_block = self._buf[: close_idx + len(EVIDENCE_CLOSE_TAG)]
                remainder = self._buf[close_idx + len(EVIDENCE_CLOSE_TAG) :].lstrip("\r\n")
                self.evidence_obj, _, self.parse_error = parse_evidence_response(raw_block)
                self.block_completed = True
                self._state = "streaming"
                self._buf = ""
                return self._emit_body(remainder)

            if len(self._buf) > self._max_block_chars:
                # Safety bailout: unclosed oversized block -> stop buffering
                self.parse_error = "evidence_block_overflow"
                self._state = "streaming"
                out = self._buf
                self._buf = ""
                return self._emit_body(out)

        return []

    def finish(self) -> list[str]:
        if self._state == "streaming" or not self._buf:
            return []
        if self._state == "collecting":
            self.parse_error = self.parse_error or "unclosed_evidence_block"
        out = self._buf
        self._buf = ""
        self._state = "streaming"
        return self._emit_body(out)

    @property
    def full_body(self) -> str:
        return "".join(self.body_chunks).strip()
