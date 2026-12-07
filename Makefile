.PHONY: install lint test eval audit run-adk

define AUDIT_SCRIPT
import importlib.metadata as md
import re
import subprocess

agpl = [
    d.metadata["Name"]
    for d in md.distributions()
    if "agpl"
    in " ".join(
        filter(
            None,
            [
                d.metadata.get("License", ""),
                d.metadata.get("License-Expression", ""),
                *(d.metadata.get_all("Classifier") or []),
            ],
        )
    ).lower()
]
assert not agpl, f"Prohibited AGPL dependencies detected: {agpl}"
print("License check passed: 0 AGPL packages.")

tracked = subprocess.check_output(["git", "ls-files"], text=True).splitlines()
forbidden_paths = [
    f
    for f in tracked
    if f == ".env"
    or f.endswith(".local.json")
    or f.endswith(".tfstate")
    or f.endswith(".tfstate.backup")
    or f.endswith("/terraform.tfvars")
    or f == "terraform.tfvars"
    or f.endswith(".sqlite3")
    or f.endswith(".db")
]
assert not forbidden_paths, f"Forbidden private/state files tracked: {forbidden_paths}"

patterns = [
    ("gcp_api_key", re.compile("AI" + "za[0-9A-Za-z_-]{35}")),
    ("github_pat", re.compile("(gh" + "p_|github_" + "pat_)[0-9A-Za-z_]{20,}")),
    ("private_key", re.compile("BEGIN " + "(?:RSA |EC |OPENSSH )?PRIVATE KEY")),
    ("bearer_sk_key", re.compile("s" + "k-[0-9A-Za-z]{20,}")),
]
hits = []
for path in tracked:
    if path.endswith(".lock"):
        continue
    try:
        text = open(path, encoding="utf-8").read()
    except Exception:
        continue
    for name, pat in patterns:
        if pat.search(text):
            hits.append((path, name))

assert not hits, f"Sensitive pattern matches found: {hits}"
print(f"Secret & privacy scan passed across {len(tracked)} tracked files.")
endef
export AUDIT_SCRIPT

install: ## Install locked project and development dependencies via uv
	uv sync --extra dev

lint: ## Run Ruff static analysis and security lint checks
	uv run ruff check src tests

test: ## Run deterministic offline unit tests
	uv run pytest -v tests/unit

eval: ## Run automated synthetic golden evaluation suite
	uv run pytest -v tests/evals

audit: ## Run dependency license check (0 AGPL) and tracked-file secret/privacy scan
	@uv run python -c "$$AUDIT_SCRIPT"

run-adk: ## Launch local Google ADK Web UI for SafeBite (requires .env with GOOGLE_API_KEY)
	uv run adk web --host 127.0.0.1 --port 8000 src
