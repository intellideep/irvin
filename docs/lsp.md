# LSP (Language Server Protocol)

The LSP API gives your agents eyes and hands. It reads compiler errors, applies code diffs safely, and writes files with full validation.

Every file mutation passes through LSP and Guardian validation before touching your disk. If a change introduces a compiler error or breaks a security rule, the engine blocks it automatically.

> 🟢 **Tip:** The graph uses a hybrid resolver that tries LSP first, then falls back to structural analysis. This keeps navigation logic centralized and available even when a language server is offline. [Code Graph API](graph.md)

## Quickstart

Before you start:
* [ ] Workspace initialized with `irvin init`
* [ ] Language server installed for your stack (`pyright`, `rust-analyzer`, `typescript-language-server`, etc.)
* [ ] LSP enabled in `.irvin.json` (`"enable_lsp": true`)

### 1. Verify the LSP pool is online

```python
import asyncio
from irvin import irvin_session

async def main():
    async with irvin_session() as session:
        if session.lsp.is_available():
            print("LSP pool is ready.")
        else:
            print("No language server could be started.")

asyncio.run(main())
```

The engine boots the correct language server for your file extension on first access and reuses it for subsequent calls.

### 2. Check for compiler errors

```python
async with irvin_session() as session:
    diagnostics = await session.lsp.get_diagnostics("src/auth.py")
    errors = [d for d in diagnostics if d.is_error]
    warnings = [d for d in diagnostics if d.is_warning]
    
    print(f"Compiler errors: {len(errors)}")
    print(f"Warnings: {len(warnings)}")
```

### 3. Apply a diff safely

```python
diff_text = """--- a/src/auth.py
+++ b/src/auth.py
@@ -10,5 +10,5 @@
 def validate_token(token: str) -> bool:
-    if not token:
-        return False
+    if not token or len(token) < 32:
+        raise ValueError("Invalid token format")
     return True
"""

result = await session.lsp.apply_diff(diff_text)

if result.success:
    print(f"Applied! +{result.lines_added} / -{result.lines_removed}")
else:
    for err in result.validation_errors:
        print(f"  Blocked: {err}")
```

### 4. Write a file with full validation

```python
async with irvin_session() as session:
    result = await session.lsp.write_file(
        file_path="src/auth.py",
        content="def validate_token(token: str) -> bool:\n    return len(token) >= 32\n",
    )
    print(result)
```

## Reading Diagnostics

Fetch compiler errors, warnings, and hints directly from the language server. This is how your agents know if their code actually compiles.

```python
async with irvin_session() as session:
    diagnostics = await session.lsp.get_diagnostics("src/auth.py")

    for diag in diagnostics:
        if diag.is_error:
            print(f"❌ Line {diag.line}: {diag.message}")
        elif diag.is_warning:
            print(f"⚠️ Line {diag.line}: {diag.message}")
        else:
            print(f"💡 Line {diag.line}: {diag.message}")
```

### Parameters

| Parameter | Type | Required | Purpose |
| :--- | :--- | :--- | :--- |
| `file` | `str` | Yes | File path relative to the workspace root. Must be non-empty. |

### Returns

A `list[Diagnostic]` containing all issues reported by the language server for the specified file.

### The Diagnostic object

| Field | Type | Purpose |
| :--- | :--- | :--- |
| `line` | `int` | Line number where the issue was detected. |
| `column` | `int` | Column number within the line. |
| `severity` | `str` | `error`, `warning`, `information`, or `hint`. |
| `message` | `str` | Human-readable description from the language server. |
| `source` | `str` or `None` | Language server that produced the diagnostic (e.g., `pyright`). |
| `code` | `str` or `None` | Server-specific error code when available. |

### Convenience properties

| Property | Returns |
| :--- | :--- |
| `is_error` | `True` when `severity` is `error` (case-insensitive). |
| `is_warning` | `True` when `severity` is `warning` (case-insensitive). |

> 🟢 **Tip:** Returns an empty list when no diagnostics are found or the language server is unavailable. This is intentional so agent loops can treat "no errors" uniformly without special-casing LSP failures.

## Safe File Editing

Never write files blindly. `apply_diff` parses your unified diff, applies it in memory, and runs it through the validation pipeline.

The pipeline checks two things in sequence:

1. **LSP validation** — no new compiler errors are introduced
2. **Guardian rule enforcement** — no regex or AST security rules are broken

If either check fails, the engine rejects the diff and leaves your disk untouched.

```python
async with irvin_session() as session:
    result = await session.lsp.apply_diff(diff_text)

    if result.success:
        print(f"Applied to {result.file_path}")
        print(f"  +{result.lines_added} lines")
        print(f"  -{result.lines_removed} lines")
        print(f"  Net: {result.net_lines_changed:+d}")
    else:
        print(f"Blocked: {result.message}")
        for err in result.validation_errors:
            print(f"  - {err}")
```

### Parameters

| Parameter | Type | Required | Purpose |
| :--- | :--- | :--- | :--- |
| `diff_text` | `str` | Yes | A valid unified diff with `---`/`+++` headers and `@@` hunks. Must be non-empty. |

### Returns

A `FileOperationResult` dataclass with the outcome of the operation.

## Safe File Writing

When you need to replace an entire file rather than apply a patch, use `write_file`. This method runs the complete **WritePipeline** validation including both Guardian rules and LSP diagnostics before persisting anything to disk.

```python
async with irvin_session() as session:
    result = await session.lsp.write_file(
        file_path="src/config.py",
        content='DATABASE_URL = "postgres://localhost/mydb"\nDEBUG = False\n',
    )
    print(result)
```

### Parameters

| Parameter | Type | Required | Purpose |
| :--- | :--- | :--- | :--- |
| `file_path` | `str` | Yes | Destination path relative to the workspace root. Must be non-empty and must not contain `..` components. |
| `content` | `str` | Yes | The complete new file content to write. |

### Security validation

The method rejects paths containing `..` components to prevent **path traversal attacks**. This ensures agents cannot write files outside the workspace boundary.

```python
# This will raise IrvinValidationError
await session.lsp.write_file("../../etc/passwd", "malicious content")
```

### Returns

A dictionary containing the operation outcome with validation status.

## The FileOperationResult object

Every `apply_diff` call returns this dataclass. It tells you exactly what happened and why.

| Field | Type | Purpose |
| :--- | :--- | :--- |
| `success` | `bool` | `True` when the diff was applied and persisted to disk. |
| `file_path` | `str` | Path of the affected file, relative to the workspace root. |
| `message` | `str` | Human-readable summary of the outcome. |
| `lines_added` | `int` | Number of lines added by the diff. |
| `lines_removed` | `int` | Number of lines removed by the diff. |
| `validation_errors` | `list[str]` | Detailed reasons the diff was rejected. Empty on success. |

### Convenience properties

| Property | Returns |
| :--- | :--- |
| `has_validation_errors` | `True` when `validation_errors` is not empty. |
| `net_lines_changed` | `lines_added - lines_removed`. Positive means the file grew. |

> 🟡 **Warning:** When `has_validation_errors` is `True`, the file remains untouched on disk. Inspect the error list to see exactly why the engine blocked the write, then ask your agent to rewrite the patch.

## Symbol Navigation (Code Graph)

Symbol navigation operations (find definition, find references) are available through the **Graph API**, which uses a hybrid resolver combining LSP, Code Graph, and semantic search strategies.

```python
async with irvin_session() as session:
    # Find definition via hybrid resolution (LSP + Graph + Search)
    location = await session.graph.find_definition(
        symbol="validate_token",
        from_file="src/auth.py",
    )
    
    if location:
        print(f"Defined at {location.display}")
        print(f"Resolved via: {location.source}")
    
    # Find all references across the codebase
    references = await session.graph.find_references(
        symbol="UserModel",
        from_file="src/db.py",
    )
    
    for ref in references:
        print(f"Used at {ref.display}")
```

### Resolution sources

The `source` field on every `CodeLocation` tells you how the engine found the symbol.

| Source | Meaning |
| :--- | :--- |
| `lsp` | The language server answered directly. Most accurate. |
| `graph` | LSP unavailable. Fell back to the structural code graph. |
| `search` | Resolved via semantic search as a last resort. |
| `unknown` | Resolution metadata was not captured. Treat as best-effort. |

See the [Code Graph API](graph.md) for full documentation of `find_definition` and `find_references`.

## Common Errors

| Error | Cause | Fix |
| :--- | :--- | :--- |
| `IrvinValidationError: file cannot be empty` | Passed an empty file path to `get_diagnostics`. | Provide a valid path relative to the workspace root. |
| `IrvinValidationError: diff_text cannot be empty` | Passed an empty string to `apply_diff`. | Provide a valid unified diff with `---`/`+++` headers and `@@` hunks. |
| `IrvinValidationError: file_path cannot be empty` | Passed an empty path to `write_file`. | Provide a valid destination path. |
| `IrvinValidationError: Path traversal not allowed` | Passed a path containing `..` to `write_file`. | Use only workspace-relative paths without parent directory references. |
| `IrvinLspError: Diff rejected by validation pipeline` | The diff introduced a new compiler error or broke a Guardian rule. | Read `result.validation_errors` and have your agent rewrite the patch. |
| `IrvinLspError: Language server unavailable` | The workspace lacks a language server for the target file extension. | Install the required LSP binary (e.g., `pyright`, `rust-analyzer`) on the host. |

## Full Reference

```python
class LspAPI:
    # Diagnostics
    async def get_diagnostics(self, file: str) -> list[Diagnostic]: ...
    
    # Safe Editing
    async def apply_diff(self, diff_text: str) -> FileOperationResult: ...
    
    # -Safe Writing (Guardian + LSP validation)
    async def write_file(
        self, 
        file_path: str, 
        content: str
    ) -> dict[str, Any]: ...
    
    # Availability
    def is_available(self) -> bool: ...

@dataclass
class Diagnostic:
    line: int
    column: int
    severity: str
    message: str
    source: str | None
    code: str | None

    @property
    def is_error(self) -> bool: ...
    
    @property
    def is_warning(self) -> bool: ...

@dataclass
class FileOperationResult:
    success: bool
    file_path: str
    message: str
    lines_added: int
    lines_removed: int
    validation_errors: list[str]

    @property
    def has_validation_errors(self) -> bool: ...
    
    @property
    def net_lines_changed(self) -> int: ...
```

## Production Checklist

Before letting autonomous agents edit your codebase, verify these items:

* [ ] You always use `apply_diff` or `write_file` instead of raw file writes to guarantee validation.
* [ ] You check `result.success` and read `validation_errors` when a diff is rejected.
* [ ] You verify `session.lsp.is_available()` before running loops that depend on compiler feedback.
* [ ] You installed the necessary language servers in your CI/CD environment (e.g., `pyright` for Python, `rust-analyzer` for Rust).
* [ ] You handle `IrvinLspError` gracefully so a crashed language server does not kill your entire agent swarm.
* [ ] You treat empty diagnostics lists as "no errors" rather than "LSP failed" when designing agent self-correction loops.
* [ ] You never pass paths containing `..` to `write_file` — the engine rejects them to prevent path traversal.
* [ ] You use `session.graph.find_definition` and `session.graph.find_references` for symbol navigation instead of expecting them on the LSP API.

## What to read next

* [Code Graph](graph.md): Use `find_definition` and `find_references` for symbol navigation with hybrid LSP + Graph resolution.
* [Guardian API](guardian.md): Learn how to write custom regex and AST rules that run alongside LSP validation in the same pipeline.
* [Agents](agent.md): See how the healer subsystem uses LSP diagnostics to automatically rewrite broken code until it compiles.
* [Risk API](risk.md): Evaluate the blast radius of a proposed diff before sending it through the LSP validation pipeline.
