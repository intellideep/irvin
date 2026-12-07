# CLI Reference

The `irvin` command-line tool provides workspace initialization, diagnostics, hybrid search, Git operations, license management, GitHub integration, and Guardian rule administration. Every command delegates business logic to the Rust engine through the Python FFI boundary — the CLI layer handles only argument parsing, user interaction, and formatted output.

## Installation

The CLI is installed automatically with the SDK:

```bash
pip install irvin
```

Verify with:

```bash
irvin version
```

## Workspace Commands

### `irvin init [path]`

Initialize an Irvin workspace at the given path (defaults to the current directory). Creates the `.irvin/` directory structure, downloads ONNX models to `~/.irvin/models` (shared across all projects), and writes `.irvin.json`.

If the target directory is not a Git repository, `init` will automatically run `git init` and create an initial commit so that loop and historian features work out of the box.

| Option | Purpose |
| :--- | :--- |
| `--skip-models` | Skip ONNX model download |
| `--force`, `-f` | Overwrite existing `.irvin.json` |

```bash
# Initialize current directory
irvin init

# Initialize a specific project
irvin init /path/to/my-project

# Skip model download (models already present)
irvin init --skip-models
```

> 🟢 **Tip:** After initialization, pin the workspace path with `export IRVIN_WORKSPACE_PATH=/path/to/project` so all subsequent CLI invocations resolve the correct workspace regardless of your current directory.

### `irvin doctor`

Run diagnostic checks on the current workspace and engine. Verifies that:

- The Rust extension is loaded
- `.irvin.json` exists and is readable
- ONNX models are present in the configured path
- The license vault is accessible
- Redis connectivity is configured
- LSP is enabled
- Proxy settings are detected

Each check is displayed in a table with a **PASS** or **FAIL** status.

### `irvin health`

Start the engine, query subsystem health, and print a live table with engine status, operational flag, and LSP availability.

### `irvin version`

Print the installed SDK version.

## Search and History

### `irvin search <query>`

Perform hybrid code search combining BM25 lexical matching, semantic vector similarity, and code graph expansion.

| Option | Default | Purpose |
| :--- | :--- | :--- |
| `--top-k`, `-k` | `5` | Number of results to return |
| `--alpha`, `-a` | `0.5` | Vector weight (`0` = pure BM25, `1` = pure vector) |
| `--type`, `-t` | *(none)* | Filter by entity type (`function`, `class`, `file`, `import`) |

```bash
# Basic search
irvin search "authentication token refresh"

# Semantic-heavy search for classes
irvin search "user profile" -a 0.8 -t class -k 10
```

Results are displayed in a scored table plus detailed panels for the top 3 matches, showing file path, line range, symbol name, and a context preview.

### `irvin history <target>`

Query the Git timeline and generate a narrative history. The target is auto-detected:

| Target shape | Interpretation |
| :--- | :--- |
| Existing file path or known extension (`.py`, `.rs`, `.js`, etc.) | File history |
| Contains `/` or `.` | Symbol history |
| Free text | Natural-language narrative query |

| Option | Default | Purpose |
| :--- | :--- | :--- |
| `--top-k`, `-k` | `10` | Number of timeline entries |

```bash
# File history
irvin history src/auth/login.py

# Symbol evolution
irvin history "validate_token"

# Natural language narrative
irvin history "how did the payment module evolve"
```

## Git Commands

| Command | Purpose |
| :--- | :--- |
| `irvin git-status` | Show branch, modified, untracked, and staged files |
| `irvin git-diff [file]` | Unified diff of working directory or staged changes |
| `irvin git-commit <message>` | Stage all changes and create a commit |
| `irvin git-log` | Show recent commit history |
| `irvin git-undo <mode>` | Undo the last commit (`soft` or `hard`) |

### `git-diff` options

| Option | Default | Purpose |
| :--- | :--- | :--- |
| `--staged`, `-s` | `false` | Show staged changes instead of working directory |

### `git-log` options

| Option | Default | Purpose |
| :--- | :--- | :--- |
| `--max`, `-n` | `20` | Maximum number of commits to display |

### `git-undo` modes

| Mode | Behavior |
| :--- | :--- |
| `soft` *(default)* | Keeps changes staged for re-commit |
| `hard` | Discards **all** changes permanently |

The `hard` mode requires `--yes` / `-y` to skip the interactive confirmation prompt:

```bash
irvin git-undo hard --yes
```

> 🟡 **Warning:** `git-undo hard` is destructive and cannot be easily reversed. Always prefer `soft` unless you are certain.

## License Commands (`irvin license`)

| Command | Purpose |
| :--- | :--- |
| `irvin license status` | Display tier, validity, expiration, fingerprint, and enabled features |
| `irvin license info` | Display detailed license info using the standalone vault reader (works even if the engine fails to boot) |
| `irvin license activate <key>` | Activate a license key and store it in the encrypted vault |
| `irvin license deactivate` | Deactivate the current license and destroy the vault (requires confirmation) |
| `irvin license purchase` | Display the machine fingerprint and purchase instructions for Irvin Pro |

```bash
# Check current tier
irvin license status

# Activate a new key
irvin license activate "eyJhbGciOiJSUzI1NiIs..."
```

## Stats Commands (`irvin stats`)

| Command | Purpose |
| :--- | :--- |
| `irvin stats show` | Display aggregated usage: LLM calls, tokens saved, compression ratio, tasks, cost, latency, cache hits, web searches |
| `irvin stats reset` | Wipe all statistics (**irreversible**, requires confirmation) |

## GitHub Commands (`irvin github`)

| Command | Purpose |
| :--- | :--- |
| `irvin github login` | Store GitHub App credentials (App ID, Installation ID, Private Key) in the OS keychain |
| `irvin github status` | Check if credentials are present in the keychain |
| `irvin github logout` | Remove all GitHub App credentials from the keychain (requires confirmation) |

The `login` command walks you through an interactive prompt:

1. Enter the **App ID** (numeric, from GitHub App settings)
2. Enter the **Installation ID** (numeric, from the installation URL)
3. Paste the **Private Key** (PEM format, ends with an empty line)
4. Optionally set a default repository owner/name for this workspace

> 🟢 **Tip:** Install the Irvin GitHub App at [github.com/apps/irvin](https://github.com/apps/irvin) before running `irvin github login`.

## Guardian Commands (`irvin guardian`)

| Command | Purpose |
| :--- | :--- |
| `irvin guardian init` | Create a default `guardian_rules.yaml` with unwrap, println, function length, and secret detection rules |
| `irvin guardian list` | List all active rules (YAML-defined and memory-learned) |
| `irvin guardian validate` | Validate `guardian_rules.yaml` syntax, regex patterns, and rule structure |
| `irvin guardian add <id> <description> <pattern>` | Add a new regex rule and reload immediately |

### `guardian add` options

| Option | Default | Purpose |
| :--- | :--- | :--- |
| `--severity`, `-s` | `warning` | `error`, `warning`, or `info` |
| `--glob`, `-g` | `*` | File glob pattern (e.g., `*.py`, `*.rs`) |

```bash
# Add a rule that blocks TODO comments in production code
irvin guardian add no-todo-prod \
  "Blocks TODO comments in production code" \
  "TODO|FIXME|HACK" \
  --severity error \
  --glob "*.py,*.rs"
```

### Default rules created by `guardian init`

| Rule ID | Severity | What it catches |
| :--- | :--- | :--- |
| `no-unwrap` | `error` | `.unwrap()` calls in Rust |
| `no-println-prod` | `warning` | `println!` macro usage |
| `max-function-lines` | `warning` | Functions exceeding 50 lines |
| `no-hardcoded-secrets` | `error` | Hardcoded passwords, API keys, tokens |

## Common Exit Codes

| Code | Meaning |
| :--- | :--- |
| `0` | Success |
| `1` | Runtime error (missing config, engine failure, validation error) |
| `2` | Invalid command-line arguments |
| `130` | Interrupted by user (Ctrl+C) |

## Production Checklist

* [ ] You run `irvin doctor` in CI/CD pipelines before executing agent workflows.
* [ ] You pin the workspace via `IRVIN_WORKSPACE_PATH` when running the CLI from arbitrary directories.
* [ ] You commit `.irvin/guardian_rules.yaml` to Git so the whole team shares the same constraints.
* [ ] You never call `irvin stats reset` in production dashboards.
* [ ] You use `irvin git-undo soft` by default; `hard` only with explicit `--yes` confirmation.
* [ ] You run `irvin guardian validate` in CI after any manual edit to the rules file.
* [ ] You store GitHub App credentials via `irvin github login` rather than personal access tokens.

## What to read next

* [Session API](session.md): Deep dive into how `irvin init` creates the `.irvin.json` configuration file and boots every subsystem.
* [Guardian API](guardian.md): Learn how `irvin guardian add` writes regex and AST rules that the Python SDK enforces at runtime.
* [License API](license.md): Understand how `irvin license activate` writes the encrypted vault that gates Pro and Enterprise features.
* [Stats API](stats.md): Explore the programmatic equivalent of `irvin stats show` for embedding usage metrics in dashboards.
* [GitHub API](github.md): Manage pull requests and comments from Python after authenticating with `irvin github login`.
