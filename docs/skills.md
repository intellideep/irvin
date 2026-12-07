# Skills

The Skills API powers continuous learning. It extracts reusable macros from successful agent interactions and surfaces them during future tasks.

When three semantically similar successes occur within a short window, the synthesizer distills them into a generalized skill pattern. Your agents automatically recall these patterns to solve similar problems faster and more accurately.

> 🟡 **Warning:** The skill synthesizer requires an active **Pro** or **Enterprise** license. On a Free tier, `synthesize` is a silent no-op and `recall` always returns an empty list.

## Quickstart

Open a session, record a successful interaction, and recall it later.

```python
import asyncio
from irvin import irvin_session

async def main():
    async with irvin_session() as session:
        # 1. Record a successful interaction
        await session.skills.synthesize(
            user_prompt="Fix the failing JWT validation tests",
            action_summary="Added a check for expired tokens before signature verification"
        )

        # 2. Recall relevant skills for a new task
        matches = await session.skills.recall(
            query="How should we handle expired authentication tokens?",
            top_k=3
        )

        for match in matches:
            print(f"[{match['relevance']:.2f}] {match['content']}")

asyncio.run(main())
```

## Synthesizing Skills

Call `synthesize` at the end of every successful agent run or loop iteration. The underlying engine accumulates these records in a sliding window. 

Once the similarity threshold is crossed, the Rust layer automatically distills the cluster into a persistent skill macro.

```python
async with irvin_session() as session:
    success = await session.skills.synthesize(
        user_prompt="Migrate the database to PostgreSQL",
        action_summary="Replaced SQLite driver with asyncpg and updated connection pooling"
    )
    
    print(f"Record accepted: {success}")
```

### Parameters

| Parameter | Type | Required | Purpose |
| :--- | :--- | :--- | :--- |
| `user_prompt` | `str` | Yes | The original goal or request that triggered the work. Must be non-empty. |
| `action_summary` | `str` | Yes | A concise description of the successful resolution. Must be non-empty. |

### Returns

A `bool` indicating whether the record was accepted into the sliding window. 

> 💡 **Note:** `synthesize` returning `True` only means the record was **accepted** into the sliding window. The actual skill macro is created asynchronously inside the Rust layer once the similarity threshold is crossed. Use `skill_count()` to detect when distillation completes.

## Recalling Skills

Before an agent starts planning, query the skill index. The engine embeds your query and ranks stored patterns by cosine similarity.

```python
async with irvin_session() as session:
    matches = await session.skills.recall(
        query="Refactor payment gateway to use Stripe webhooks",
        top_k=5
    )

    for match in matches:
        print(f"Skill ID: {match['skill_id']}")
        print(f"Source: {match['source']}")
        print(f"Pattern: {match['content']}")
```

### Parameters

| Parameter | Type | Required | Default | Purpose |
| :--- | :--- | :--- | :--- | :--- |
| `query` | `str` | Yes | — | The semantic search string. Must be non-empty. |
| `top_k` | `int` or `None` | No | `5` | Maximum number of patterns to return. Must be at least `1`. |

### Result fields

Every dictionary returned by `recall` contains:

| Field | Type | Purpose |
| :--- | :--- | :--- |
| `skill_id` | `str` | Unique identifier of the synthesized macro. |
| `content` | `str` | The generalized, reusable pattern text. |
| `relevance` | `float` | Cosine similarity score between `0.0` and `1.0`. |
| `source` | `str` | Origin of the pattern (`synthesized`, `heuristic`, or `llm`). |

Only patterns that cross the internal relevance threshold (default `0.85`) are returned.

## Inspecting the Index

Check the health and size of the skill database. 

```python
async with irvin_session() as session:
    if session.skills.is_available():
        count = session.skills.skill_count()
        print(f"Active skill macros: {count}")
    else:
        print("Skill synthesizer unavailable. Check your Pro license.")
```

## Debugging Distillation

When `synthesize` returns `True` but `skill_count()` never increments, the distillation pipeline is silently failing. Use `diagnostics()` to inspect the synthesizer's internal state. 

```python
async with irvin_session() as session:
    state = session.skills.diagnostics()
    
    print(f"Available:        {state['is_available']}")
    print(f"ONNX session:     {state['embedder_has_session']}")
    print(f"Skill count:      {state['skill_count']}")
    print(f"Threshold:        {state['synthesis_threshold']}")
    print(f"Window buffered:  {state['sliding_window_size']}/3")
```

### Diagnostic fields

| Field | Type | Interpretation |
| :--- | :--- | :--- |
| `embedder_has_session` | `bool` | `True` when the ONNX sentence embedder has a live session. When `False`, `encode_single()` falls back to deterministic hash-based vectors whose cosine similarity between different inputs is near zero, silently preventing distillation. |
| `skill_count` | `int` | Current number of patterns stored in the index. |
| `synthesis_threshold` | `float` | Minimum cosine similarity required between consecutive successes in the sliding window to trigger distillation. |
| `sliding_window_size` | `int` | How many successes are currently buffered. Distillation only fires once this reaches **3**. |
| `is_available` | `bool` | Whether the synthesizer is licensed and loaded. |

### Common diagnostic patterns

| Symptom | Likely cause |
| :--- | :--- |
| `embedder_has_session=False` while other flows (memory, engram) work | The ONNX session for the skill embedder failed to load. Check that `~/.irvin/models/all-MiniLM-L6-v2/model.onnx` exists and your Pro license is active. |
| `sliding_window_size < 3` after several `synthesize` calls | Records are being rejected by the license gate or the dedup threshold (`>= 0.92`) is reinforcing an existing pattern instead of filling the window. |
| `sliding_window_size = 3` but `skill_count` unchanged | Cosine similarity between the three buffered prompts is below `synthesis_threshold`. Try with more semantically similar prompts. |

## Common Errors

| Error | Cause | Fix |
| :--- | :--- | :--- |
| `recall` returns an empty list | Running on a Free tier license, or embedder failed to load. | Activate a Pro license using `session.license.activate()`. |
| `synthesize` returns `False` silently | The Pro license is inactive or the storage write failed. | Verify your license status and check engine health. |
| `synthesize` returns `True` but no skill appears | `embedder_has_session=False` (hash fallback) or similarity below threshold. | Call `diagnostics()` and verify the ONNX session is live. |
| `ValueError: query cannot be empty` | Passed an empty string to `recall`. | Provide a meaningful semantic query. |
| `ValueError: user_prompt cannot be empty` | Passed an empty string to `synthesize`. | Provide the original user goal. |
| `IrvinSkillError: Skill synthesizer unavailable` | The underlying vector index or embedder failed to initialize. | Ensure ONNX models are downloaded and the engine is healthy. |

## Full Reference

```python
class SkillsAPI:
    def is_available(self) -> bool: ...
    
    def skill_count(self) -> int: ...
    
    def diagnostics(self) -> dict[str, Any]: ...
    
    async def recall(
        self, 
        query: str, 
        top_k: int | None = None
    ) -> list[dict[str, Any]]: ...
    
    async def synthesize(
        self, 
        user_prompt: str, 
        action_summary: str
    ) -> bool: ...
```

## Production Checklist

Before deploying autonomous loops that rely on continuous learning, verify these items:

* [ ] You confirmed an active **Pro** or **Enterprise** license is installed on the host machine.
* [ ] You call `synthesize` immediately after a successful `agent.run()` or `loop.run()` to feed the sliding window.
* [ ] You inject the results of `recall` into your agent's system prompt before it begins planning.
* [ ] You check `is_available()` in CI/CD pipelines to gracefully degrade when the embedder fails to load.
* [ ] You understand that skill creation is asynchronous and requires multiple similar successes to trigger distillation.
* [ ] You call `diagnostics()` during smoke tests to confirm `embedder_has_session=True` before relying on skill synthesis in production.

## What to read next

* [Loops](loops.md): See how autonomous loops trigger skill synthesis automatically upon convergence.
* [Agents](agent.md): Learn how to inject recalled skills into an agent's context to accelerate planning.
* [License API](license.md): Verify your tier and feature gates before relying on Pro-only subsystems.
