# CLI reference

```text
evalkit [OPTIONS] COMMAND [ARGS]...
```

## Global options

| Flag | Description |
|---|---|
| `--version` | Print `evalkit <version>` and exit with code 0. |
| `--help` | Show help. |

## `evalkit run`

Compare the baseline and candidate retrievers described in a YAML config.

| Flag | Short | Default | Description |
|---|---|---|---|
| `--config PATH` | `-c` | required | YAML config file. See [Configuration](config.md). |
| `--output {terminal,html,json}` | `-o` | `terminal` | Report format. `json` goes to stdout, `html` to a file. |
| `--html-path PATH` | | `report.html` | Where `--output html` writes. |
| `--template PATH` | | built-in | Jinja2 template for the HTML report. `examples/templates/report.html` is used automatically when it exists in the current directory. |
| `--verbose` | `-v` | off | Print progress details to stderr. |

Warnings and errors go to stderr, so `--output json` keeps stdout machine-readable.

### Exit codes

| Code | Meaning | Exception |
|---|---|---|
| 0 | Success | none |
| 1 | Invalid configuration, missing file, or an unusable retriever | `ConfigError` |
| 2 | Daily judge budget (`judge.max_rpd`) exhausted | `DailyLimitExceeded` |
| 3 | Judge calls kept failing with retryable errors until `judge.max_attempts` ran out | `RetriesExhaustedError` |
| 4 | Judge failure that retrying cannot fix (bad key, missing model, unreachable server) or more than 20% of questions failed | `JudgeError` (including `ModelNotFoundError`) |

A single failed question does not stop the run: it is logged as a warning, listed in the report
and excluded from the scores. If more than 20% of the questions fail, the run aborts with code 4.

### Examples

```bash
# Terminal table
evalkit run --config examples/eval-demo.yaml

# Machine-readable output
evalkit run -c examples/eval-demo.yaml -o json > result.json

# Shareable page
evalkit run -c examples/eval-demo.yaml -o html --html-path report.html

# React to failures in a script
evalkit run -c eval.yaml -o json > result.json
case $? in
  0) echo "ok" ;;
  2) echo "daily limit reached" ;;
  *) echo "evaluation failed" ;;
esac
```
