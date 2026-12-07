# Changelog

The changelog automatically documents every code change Irvin makes. It tracks modified files, assesses risk levels, and generates human-readable impact narratives. 

You use it to audit AI actions, understand the blast radius of automated edits, and track down exactly which agent or loop introduced a specific change.

## Quickstart

Open a session and fetch the most recent changes made by your agents or loops.

```python
import asyncio
from irvin import irvin_session

async def main():
    async with irvin_session() as session:
        # Check if changelog recording is active
        if not session.changelog.is_enabled():
            print("Changelog is disabled. Run 'irvin init' to set it up.")
            return

        result = await session.changelog.get_entries(limit=3)

        for entry in result.entries:
            print(f"{entry.actor} modified {entry.files_modified} files")
            print(f"Risk: {entry.risk_level} | Goal: {entry.goal}")

asyncio.run(main())
```

The engine records these entries automatically whenever an agent applies a diff, a loop finishes an iteration, or you use the CLI to edit files.

## Checking Availability

Before querying entries, verify that the changelog subsystem is actually recording changes. The `.irvin/changes` directory must exist in your workspace for entries to be captured.

```python
async with irvin_session() as session:
    if session.changelog.is_enabled():
        print("Changelog is active and recording changes.")
    else:
        print("Changelog directory not found. No entries are being recorded.")
```

## Fetching Entries

Pull recent changelog entries as fully typed `ChangelogEntry` dataclass instances. Results are sorted by timestamp in descending order (newest first).

```python
async with irvin_session() as session:
    result = await session.changelog.get_entries(limit=10)
    
    print(f"Found {result.total_count} total changes.")
    
    for entry in result.entries:
        print(f"[{entry.timestamp}] {entry.command} by {entry.actor}")
        print(f"  Risk: {entry.risk_level} | Files: {entry.files_modified}")
        print(f"  Goal: {entry.goal}")
```

### Parameters

| Parameter | Type | Required | Default | Purpose |
| :--- | :--- | :--- | :--- | :--- |
| `limit` | `int` or `None` | No | `10` | Maximum number of entries to return. Must be at least `1`. |

### Returns

A `ChangelogResult` dataclass wrapping the list of entries and pagination metadata. Use `.to_dict()` on the result or any entry if you need the raw dictionary form for JSON serialization.

## Generating Narratives

Raw entries tell you **what** changed. Narratives tell you **why** it changed and what the downstream impact is. 

The narrative generator reads the change record, analyzes the affected symbols, and returns a Markdown-formatted summary.

```python
async with irvin_session() as session:
    result = await session.changelog.get_entries(limit=1)
    target_id = result.entries[0].change_id

    markdown_report = await session.changelog.generate_narrative(target_id)
    print(markdown_report)
```

> 🟢 **Tip:** Narratives are perfect for attaching to Pull Request descriptions or sending to Slack webhooks after an autonomous loop finishes.

### Parameters

| Parameter | Type | Required | Default | Purpose |
| :--- | :--- | :--- | :--- | :--- |
| `change_id` | `str` | Yes | | The unique identifier of the change record. Must be non-empty. |

### Returns

A Markdown-formatted `str` containing the full impact narrative for the specified change.

## Finding Specific Changes

If you know the exact `change_id` from a telemetry alert or a loop report, fetch it directly without paginating through the whole list.

```python
async with irvin_session() as session:
    entry = await session.changelog.get_entry_by_id("chg_8f7a9b2c")
    
    if entry:
        print(f"Found: {entry.goal}")
        print(f"Risk: {entry.risk_level} | Actor: {entry.actor}")
    else:
        print("Change record does not exist.")
```

This method searches the most recent 100 entries under the hood. For deep historical searches across thousands of commits, use the [Historian API](historian.md) instead.

### Parameters

| Parameter | Type | Required | Default | Purpose |
| :--- | :--- | :--- | :--- | :--- |
| `change_id` | `str` | Yes | | The unique identifier of the change record. Must be non-empty. |

### Returns

A `ChangelogEntry` dataclass when found, or `None` when the ID does not exist in the recent window.

## Data Models

### ChangelogEntry

Every entry contains the metadata needed to reconstruct what happened and why.

| Field | Type | Purpose |
| :--- | :--- | :--- |
| `change_id` | `str` | Unique identifier for the change record. |
| `timestamp` | `str` | ISO 8601 timestamp of when the change occurred. |
| `command` | `str` | The operation type (`edit`, `plan`, `loop`, `heal`). |
| `actor` | `str` | Who made the change (`user`, `ai_assistant`, `loop_agent`). |
| `files_modified` | `int` | Total number of files touched. |
| `risk_level` | `str` | Assessed risk (`low`, `medium`, `high`, `critical`). |
| `goal` | `str` | The natural language objective that triggered the change. |
| `link` | `str` | Optional URL or reference link associated with the change. |

### ChangelogResult

Wraps a list of entries along with pagination metadata.

| Field | Type | Purpose |
| :--- | :--- | :--- |
| `entries` | `list[ChangelogEntry]` | The list of changelog records. |
| `total_count` | `int` | Total number of entries returned in this result. |
| `limit` | `int` | The maximum number of entries requested. |

## Common Errors

| Error | Cause | Fix |
| :--- | :--- | :--- |
| `IrvinValidationError: limit must be at least 1` | You passed `0` or a negative number to `get_entries`. | Pass a positive integer, or omit the argument to use the default (10). |
| `IrvinValidationError: change_id cannot be empty` | You passed an empty string or `None` to `generate_narrative`. | Ensure you are passing a valid `change_id` from a `ChangelogEntry`. |
| `IrvinInternalError: Change record not found` | The ID does not exist in the changelog index. | Verify the ID using `get_entries`, or check if the changelog directory was cleared. |

## Full Reference

```python
class ChangelogAPI:
    def is_enabled(self) -> bool: ...
    
    async def get_entries(
        self, 
        limit: Optional[int] = None
    ) -> ChangelogResult: ...
    
    async def generate_narrative(
        self, 
        change_id: str
    ) -> str: ...
    
    async def get_entry_by_id(
        self, 
        change_id: str
    ) -> Optional[ChangelogEntry]: ...
```

## Production Checklist

Before relying on the changelog for compliance or auditing, verify these items:

* [ ] You call `is_enabled()` at startup to confirm the `.irvin/changes` directory exists.
* [ ] You capture `change_id` from loop reports to link autonomous actions to their impact narratives.
* [ ] You monitor `risk_level` fields to trigger human-in-the-loop approvals for `high` or `critical` changes.
* [ ] You route `generate_narrative` outputs to your team's PR templates or incident management tools.
* [ ] You understand that the changelog tracks Irvin's actions, while the Historian tracks the broader Git timeline.

## What to read next

* [Historian](historian.md): Query the entire Git timeline and track symbol evolution over months or years.
* [Risk API](risk.md): Evaluate the blast radius of proposed changes before they are applied.
* [Guardian](guardian.md): Enforce regex and AST rules to block unsafe changes from reaching the changelog in the first place.
