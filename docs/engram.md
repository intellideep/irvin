# Engrams (Biological Memory)

Engrams are biological memories. Unlike flat vector stores, every engram carries emotional weight and biological importance. 

Memories decay over time following Ebbinghaus curves. Emotional or frequently accessed memories survive, consolidate into semantic summaries, and resist forgetting. You use engrams to give your agents long-term context that feels human.

## Quickstart

Store a memory with emotional context, then recall it.

```python
import asyncio
from irvin import irvin_session

async def main():
    async with irvin_session() as session:
        # Store a memory with negative valence (a bad experience)
        engram_id = await session.engram.store(
            content="User rejected unwrap() in production Rust code",
            valence=-0.8,
            importance=0.9,
            tags=["rust", "safety"]
        )
        print(f"Stored: {engram_id}")

        # Recall it semantically
        results = await session.engram.recall("production safety", top_k=3)
        print(f"Found {results.total_active} memories")

asyncio.run(main())
```

## Emotional & Biological Properties

Every engram is scored on two axes. Values outside these ranges are automatically clamped.

| Property | Range | Purpose |
| :--- | :--- | :--- |
| **Valence** | `-1.0` to `1.0` | Emotional tone. `-1.0` is traumatic, `1.0` is euphoric. |
| **Importance** | `0.0` to `1.0` | Retention strength. `0.0` fades quickly, `1.0` is critical. |

```python
await session.engram.store(
    content="Always use dataclasses for configuration",
    valence=0.4,      # Mildly positive preference
    importance=0.7,   # High retention
    tags=["python", "style"]
)
```

> 🟢 **Tip:** The internal data model also includes an `arousal` property (emotional intensity, `0.0` to `1.0`) accessible via `memory.emotional.arousal` on recalled engrams. Arousal is managed automatically by the engine and is not exposed as a parameter in the `store()` method.

## Recall with Emotional Context

Standard semantic search finds relevant memories. Adding `emotional_context` filters those results by mood. This lets your agent recall happy memories when the user is happy, or cautious memories when the user is frustrated.

```python
async with irvin_session() as session:
    # Only recall positive memories
    results = await session.engram.recall(
        query="team collaboration",
        top_k=5,
        emotional_context=0.8  # Filters for memories with valence near 0.8
    )
    
    for memory in results.active_memories:
        print(f"{memory.content} (Valence: {memory.emotional.valence})")
```

The `RecallResult` object splits memories into two lists:
* **`active_memories`**: Matched the query and passed the importance threshold.
* **`blocked_memories`**: Matched the query but were filtered out due to low importance, decay, or emotional mismatch.

Each `Engram` object in `active_memories` exposes nested properties:
* **`memory.content`**: The text of the memory.
* **`memory.emotional.valence`**: The emotional tone (`-1.0` to `1.0`).
* **`memory.emotional.arousal`**: The emotional intensity (`0.0` to `1.0`).
* **`memory.biological.importance`**: The current retention strength.
* **`memory.biological.decay_rate`**: How fast the memory is fading.
* **`memory.biological.memory_type`**: `episodic`, `semantic`, or `procedural`.
* **`memory.metadata.tags`**: Associated labels (e.g. `["rust", "safety"]`).
* **`memory.metadata.access_count`**: Number of times this memory was recalled.

## Memory Decay

Biological memories fade. Call `apply_decay` periodically to simulate time passing and prevent unbounded memory growth.

The `factor` controls intensity. `0.0` causes maximum forgetting. `1.0` preserves everything. Only unconsolidated episodic memories are affected.

```python
async with irvin_session() as session:
    # Simulate a week passing (moderate decay)
    affected_count = await session.engram.apply_decay(factor=0.6)
    print(f"{affected_count} memories faded")
```

## Reinforcement & Feedback

When a user reacts to an agent's output, feed that signal back into the engram. This adjusts the memory's importance and decay rate.

```python
async with irvin_session() as session:
    await session.engram.apply_feedback(
        engram_id="uuid-of-the-engram",
        feedback_type="positive"
    )
```

### Feedback Signals

| Signal | Effect on Memory |
| :--- | :--- |
| `positive` | Increases importance, slows decay. |
| `negative` | Decreases importance, accelerates decay. |
| `ignored` | Slightly increases decay rate. |
| `remember` | Marks as permanent (max importance, zero decay). |
| `forget` | Marks for immediate deletion (min importance, max decay). |

## Data Models

### RecallResult

Wraps the active and blocked memories from a recall operation.

| Field | Type | Purpose |
| :--- | :--- | :--- |
| `active_memories` | `list[Engram]` | Memories that matched the query and passed all thresholds. |
| `blocked_memories` | `list[Engram]` | Memories that matched semantically but were filtered out. |
| `total_active` | `int` *(property)* | Convenience count of active memories. |
| `total_blocked` | `int` *(property)* | Convenience count of blocked memories. |

### Engram

A single biological memory unit.

| Field | Type | Purpose |
| :--- | :--- | :--- |
| `id` | `str` | Unique identifier for the engram. |
| `content` | `str` | The text of the memory. |
| `emotional` | `EmotionalProperties` | Emotional tone and intensity. |
| `biological` | `BiologicalProperties` | Retention strength, decay rate, and memory type. |
| `metadata` | `EngramMetadata` | Timestamps, access counts, and tags. |
| `confidence` | `float` | Confidence score of the memory embedding. |
| `consolidated` | `bool` | Whether the memory has been promoted to semantic form. |

### EmotionalProperties

| Field | Type | Purpose |
| :--- | :--- | :--- |
| `valence` | `float` | Emotional tone from `-1.0` (traumatic) to `1.0` (euphoric). |
| `arousal` | `float` | Emotional intensity from `0.0` (calm) to `1.0` (intense). |

### BiologicalProperties

| Field | Type | Purpose |
| :--- | :--- | :--- |
| `importance` | `float` | Retention strength from `0.0` (forgettable) to `1.0` (critical). |
| `decay_rate` | `float` | How aggressively the memory fades over time. |
| `memory_type` | `str` | `episodic`, `semantic`, or `procedural`. |

### EngramMetadata

| Field | Type | Purpose |
| :--- | :--- | :--- |
| `created_at` | `int` | Unix timestamp of creation. |
| `last_accessed` | `int` | Unix timestamp of the last recall. |
| `access_count` | `int` | Number of times this memory was recalled. |
| `tags` | `list[str]` | Associated categorical labels. |

## Common Errors

| Error | Cause | Fix |
| :--- | :--- | :--- |
| `IrvinValidationError: content cannot be empty` | Passed an empty string to `store`. | Provide valid text content. |
| `IrvinValidationError: query cannot be empty` | Passed an empty string to `recall`. | Provide a semantic search query. |
| `IrvinValidationError: top_k must be at least 1` | Passed `0` or a negative number to `recall`. | Pass a positive integer, or omit the argument to use the default (10). |
| `IrvinInternalError: engram store unavailable` | Embedder or storage backend failed to initialize. | Check engine health via `session.health()`. |

## Full Reference

```python
class EngramAPI:
    async def store(
        self, 
        content: str, 
        valence: float = 0.0, 
        importance: float = 0.5, 
        tags: list[str] | None = None
    ) -> str: ...
    
    async def recall(
        self, 
        query: str, 
        top_k: int | None = None, 
        emotional_context: float | None = None
    ) -> RecallResult: ...
    
    async def apply_decay(self, factor: float) -> int: ...
    
    async def apply_feedback(
        self, 
        engram_id: str, 
        feedback_type: str | FeedbackType
    ) -> dict[str, Any]: ...
```

## Production Checklist

Before shipping engram-driven agents to production, verify:

* [ ] You map user reactions (thumbs up/down) directly to `apply_feedback` calls.
* [ ] You run `apply_decay` on a scheduled cron job to prevent infinite memory bloat.
* [ ] You use `emotional_context` in recall to align agent responses with the user's current sentiment.
* [ ] You persist critical system rules using the `remember` feedback type so they never decay.

## What to read next

* [Memory API](memory.md): The long-term semantic memory system that complements biological engrams with flat vector embeddings.
* [Agents](agent.md): See how agents get their own scoped engram store that isolates biological memories from other agents.
* [Skills](skills.md): Understand how the skill synthesizer consumes successful engram-guided interactions to build reusable patterns.
