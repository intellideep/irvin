"""Skills API for pattern recall and continuous synthesis from successful interactions."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Optional

if TYPE_CHECKING:
    from irvin.irvin_core import SkillTools


class SkillsAPI:
    """Continuous learning subsystem for recalling and synthesizing skill patterns.

    Skills are generalized macros extracted from successful user interactions.
    When a prompt and its resolution are recorded via synthesize(), the underlying
    SkillSynthesizer clusters similar successes and distills them into reusable
    patterns. Future calls to recall() return the most relevant patterns ranked
    by cosine similarity against the query embedding.
    """

    __slots__ = ("_skills",)

    def __init__(self, skill_tools: SkillTools) -> None:
        self._skills = skill_tools

    def is_available(self) -> bool:
        """Check whether the skill synthesizer is initialized and licensed.

        Synchronous: returns immediately without crossing the async boundary.
        Returns False when the Pro license is inactive or when the embedder
        required for semantic matching failed to load.
        """
        return bool(self._skills.is_available())

    def skill_count(self) -> int:
        """Return the total number of synthesized skill patterns in the index.

        Synchronous: reads the in-memory DashMap length. Safe to call in tight
        polling loops without yielding to the event loop.
        """
        return int(self._skills.skill_count())

    def diagnostics(self) -> dict[str, Any]:
        """Return a snapshot of the synthesizer's internal state for debugging.

        Synchronous: reads atomic counters and configuration without crossing
        the async boundary. Intended for troubleshooting stalled distillation
        in scripts like 11_skill_synthesis.py.

        The returned dictionary contains:

        * ``embedder_has_session`` — True when the ONNX sentence embedder has
          a live session. When False, encode_single() falls back to
          deterministic hash-based vectors whose cosine similarity between
          different inputs is near zero, silently preventing distillation.
        * ``skill_count`` — current number of patterns in the index.
        * ``synthesis_threshold`` — minimum cosine similarity required between
          consecutive successes in the sliding window to trigger distillation.
        * ``sliding_window_size`` — how many successes are currently buffered.
          Distillation only fires once this reaches three.
        * ``is_available`` — whether the synthesizer is licensed and loaded.
        """
        raw = self._skills.diagnostics()
        return {
            "embedder_has_session": bool(raw["embedder_has_session"]),
            "skill_count": int(raw["skill_count"]),
            "synthesis_threshold": float(raw["synthesis_threshold"]),
            "sliding_window_size": int(raw["sliding_window_size"]),
            "is_available": bool(raw["is_available"]),
        }

    async def recall(
        self, query: str, top_k: Optional[int] = None
    ) -> list[dict[str, Any]]:
        """Retrieve skill patterns most relevant to the given query.

        The query is embedded and compared against the skill index using cosine
        similarity. Only patterns above the configured relevance threshold
        (default 0.85) are returned. When top_k is omitted, the Rust layer
        defaults to five results.

        Each entry in the returned list contains skill_id, content, relevance
        as a float between zero and one, and source indicating whether the
        pattern was synthesized, heuristic, or produced by an LLM.
        """
        if not query or not query.strip():
            raise ValueError("query cannot be empty")
        if top_k is not None and top_k < 1:
            raise ValueError("top_k must be at least 1")

        results = await self._skills.recall(query, top_k)
        return [
            {
                "skill_id": r.skill_id,
                "content": r.content,
                "relevance": r.relevance,
                "source": r.source,
            }
            for r in results
        ]

    async def synthesize(self, user_prompt: str, action_summary: str) -> bool:
        """Record a successful interaction as a candidate for skill synthesis.

        The synthesizer accumulates recent successes in a sliding window of
        three entries. When consecutive interactions share a similar embedding
        (cosine similarity >= 0.85), they are distilled into a reusable skill
        pattern. Duplicate patterns are reinforced instead of creating new
        entries.

        Returns True when the record was accepted into the window. The actual
        skill creation happens asynchronously inside the Rust layer once the
        similarity threshold is crossed, so callers should poll skill_count()
        to detect when distillation completes.
        """
        if not user_prompt or not user_prompt.strip():
            raise ValueError("user_prompt cannot be empty")
        if not action_summary or not action_summary.strip():
            raise ValueError("action_summary cannot be empty")

        return bool(await self._skills.synthesize(user_prompt, action_summary))
