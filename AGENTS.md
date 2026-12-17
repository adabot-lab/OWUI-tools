# AGENTS.md — OWUI-tools

Mono-repo of containerized tools around Open WebUI, composed via Docker
Compose include-trees. Python-first. Deploy target: .209.

## Layout

- Each subdir is a self-contained service (own Dockerfile, compose, README).
- `deprecated/` holds unmaintained variants — do not extend them.
- Root `docker-compose.yml` — tracked include-composition of all subdir
  services (its header comment claiming git-exclusion is stale).
- `local.docker-compose.yml` and `local2.docker-compose.yml` — git-excluded
  smoke overrides (`local.*` gitignore rule / `.git/info/exclude`). These
  files DEFINE the `ollama-tools` and `searxng` networks.

## Hard rules

- **Branch `dev` only — never commit to `main`.** Deployment pulls `dev`.
- **Docker-only tooling.** The host stays clean: no pip installs, no host
  venvs. Host `python3` stdlib scripts (no third-party imports) are allowed.
- **Run compose from the repo ROOT.** Subdir compose files reference the
  `ollama-tools` network without defining it, so `docker compose` inside a
  subdir fails on the undefined network. Use
  `docker compose -f local.docker-compose.yml up -d --build <service>`.
- Local commits only; **no push without explicit user instruction**.
- Never commit secrets — `.env` is gitignored everywhere; every service
  ships `.env.example`.

## Conventions

- Conventional commits: `feat|fix|chore|docs|test(scope): summary`.
- Subdir services join the shared `ollama-tools` network.
- Production on .209 uses `/home/shadow01/docker-compose.yml` (open-webui
  stack), which includes the same subdir compose files.
- websearch-mcp intercepts reddit.com URLs in `_fetch_page` and serves them
  from the hosted Browserless `/smart-scrape` tier
  (`fallback_cascade.run_reddit_route`), gated by `USE_FALLBACK_CASCADE=yes`
  + `BROWSERLESS_API_KEY`. ZenRows is skipped for Reddit (1/3 threads, 25
  credits); Wayback holds no thread snapshots. Never route reddit through the
  browser/stealth escalation tiers — they cannot read comments. `search_reddit`
  stays on the retired RSS backend and degrades honestly with
  `backend_unavailable`; do not "fix" a reddit 404 by re-adding escalation or
  changing the feed URL shape — there is no working free upstream.
  Served-content contract (2026-12-14): the smart-scrape response's
  `metadata.title` is the title source — `onlyMainContent` strips `<head>`,
  so the served HTML carries no `<title>`. Comment text is extracted
  single-pass (`_clean_reddit_text`, trafilatura `fast=True`); the default
  chain's fallback pass duplicates shreddit comments. Comment coverage is
  partial upstream (lazy-loaded renders) — accepted; do not add
  waitFor/scroll actions without revisiting the 30 s MCP client cap.
  Served-page chrome (2026-12-15, survey `261215`): some thread renders
  pass a few hundred chars of comment sort toolbar and rotating ad copy
  through onlyMainContent — transient render variance, not stable enough
  to strip; accept it as cosmetic residue.
  Stable banner lines (recheck `261215`): the archived-post notice and
  the moderator-announcement header are page-state chrome, byte-stable
  wherever they appear — stripped whole-line-exact in `_clean_reddit_text`
  (both paths). Per-comment placeholders (`Comment deleted by user`) are
  comment data, not chrome — kept as accepted residue like rotating ad
  copy.
  Known benign log artifact (mcp 1.30.0 + anyio 4.16.0, verified
  2026-12-15): a clean client `DELETE /mcp` teardown logs one
  `Error in standalone SSE writer` (`anyio.ClosedResourceError`) ERROR
  traceback — upstream python-sdk #3833 closed not-planned for 1.x; do not
  chase it. Triage detail: vault `Infra/Services/websearch-mcp.md`.
- websearch-mcp block-class fallback cascade (`fallback_cascade.run_cascade`,
  g2.com + glassdoor) runs the tier ladder zenrows → browserless → wayback.
  `CASCADE_WAYBACK_ONLY_DOMAINS` (comma-separated, default empty = inert)
  routes a listed domain straight to the wayback tier, skipping both hosted
  tiers: `g2.com` is wayback-only on .209 because both hosted tiers are
  measured failing on g2 (ZenRows 422/504 after ~35–180 s, uncharged;
  Browserless `ok=false` ~21 s, ~10 units/call; Wayback serves ~5–15 s). Do
  not remove `g2.com` from the list without a fresh measured clearance;
  glassdoor stays on the full cascade.

## Repo topology & RAG (fleet reference; topology 2026-11-03, ingestion guards 2026-11-13)

- **Remotes:** `origin` = `git@github.com:adabot-lab/OWUI-tools.git` — the
  authoritative remote per live `git remote -v`. `gdshadow01/OWUI-tools`
  exists as `upstream` (fork parent); older notes naming `gdshadow01` as the
  repo remote are stale.
- **Branch truth:** local `dev` is authoritative and may run AHEAD of
  `origin/dev` by design (local-only commits; no push without explicit user
  instruction). Before trusting the remote-tracking ref, check live with
  `git ls-remote origin dev`.
- **Sparse checkout:** sparse patterns exist in `.git/info/sparse-checkout`
  (`core.sparseCheckout=true`), but `RAG/01_My_Little_RAG_Ingestion/` IS
  materialized locally (byte-identical to dev HEAD, verified 2026-12-16).
  Genuinely absent files can still be read via `git show dev:<path>`.
- **`litellm/config/strip_hermes.py`:** LiteLLM pre-call hook that rewrites
  "Hermes Agent"/"Hermes" -> "the agent" in system prompts before requests
  to zai/glm models are forwarded (case-sensitive on purpose).
- **RAG services** (include-trees pulled in by the root compose):
  - `RAG/01_My_Little_RAG_Ingestion/` — one-shot ingestion service
    `my-rag-ingest-only` (run from repo root:
    `docker compose run --rm my-rag-ingest-only`; shared env `RAG/.env`,
    symlinked as `RAG/01/.env`; batch-size knob `QDRANT_BATCH_SIZE`,
    default 64, read in `qdrant_ops.py`). P1 correctness guards (live):
    - **Source readiness:** `EXPECTED_SOURCES` (comma-separated roots
      under `input/`) aborts ingestion when any listed root is missing
      or empty. NOT a whitelist — the scanner still ingests all of
      `input/`. Compose passes the var through explicitly
      (`docker-compose.yml` environment entry; `.env` alone does NOT
      reach the container).
    - **Deletion durability:** `metadata/pending_deletions.json`
      (outside `input/`) is persisted before the path-map drop and
      acknowledged only after verified Qdrant deletion (delete +
      `count == 0`); un-acked entries are retried idempotently; a
      failed deletion exits nonzero — never a warning.
    - **Deletion-only runs:** processed collections are the union of
      new-chunk + deletion-bearing collections, so a pure-deletion run
      needs no embedding endpoint.
    - **Truthful exit codes:** the entrypoint propagates Python's real
      exit code (`compose --exit-code-from` is now truthful).
    - **Exclusions:** `.git` dirs and `README.md` files are never
      ingested (`EXCLUDED_DIR_NAMES` / `EXCLUDED_FILENAMES`,
      env-tunable); pre-existing metadata for excluded paths is carried
      forward, not purged.
    - **Vector-config safety:** a vector-config mismatch aborts;
      collection recreation only with `FORCE_REINDEX=true`.
    - **Mass-removal guard:** ingestion stops with a preview when
      >= max(20% of stored files, 20 files) vanish, unless
      `MASS_REMOVAL_MANIFEST` covers them.
    - **Oversized-chunk guards (plan 261216):** markdown base64 data-URI
      images are stripped at preprocessing (`[Bild]` / `[Bild: <alt>]`
      placeholder, all suffixes); any remaining unbreakable unit is
      char-split so no emitted chunk exceeds `EMBED_MAX_TEXT_CHARS`
      (lossless join; drop + ERROR only as last resort, naming source +
      doc_id); `EMBED_MAX_TEXT_CHARS` (default 10000, env-tunable) has a
      startup alignment check (`> MAX_CHUNK_SIZE * 4`), and the Qdrant
      embed guard skips-not-aborts on it.
    - **Truthful error exit:** `_fail_if_errors` — any ERROR-level log
      event (incl. not-fully-embedded files) makes the run exit 1;
      `compose --exit-code-from` propagates it.
  - `RAG/02_My_Little_RAG/` — production retrieval service
    (`my_little_rag-retrieval`; MCP + OpenAPI transports; reranker add-on
    `reranker.py`, fails open).
  - `RAG/03_My_Litte_RAG_Laws/` — laws corpus pipeline (the dir-name typo
    "Litte" is real — keep it).
  - `RAG/04_My_Little_RAG_qdrant/` — Qdrant storage service.
- **Vergabe corpus delivery chain:** three Git authorities on Forgejo
  (LAN): `Vergaberechtsprechung` (GitHub pull mirror, write path
  GitHub-only), `vergabe-aufsaetze`, `vergabe-kommentare` (native, no
  GitHub). Wodan publishes 07:00 (`cron-vergabe-sync.sh`: autopush ->
  lit-publish -> mirror-sync); .209 pulls 07:30
  (`vergabe-consumers-pull.sh`, read-only deploy keys, fail-closed
  ff-only); ingestion 03:30 reads `input/` only. Input layout under
  `input/Vergaberechtsprechung/`: `Rechtsprechung/Entscheidungsgründe`,
  `Aufsätze`, `Kommentare` — all route to collection
  `vergaberechtsprechung`.
- **Qdrant collections (live 2026-11-03):** `vergaberechtsprechung` 14,085
  points; `vault` 14,363; `user_manual_vergabeplattform` 1,894;
  `vergabe_berlin-regelungen` 1,537; `openwebui-docs` 1,501;
  `vergabe_howtos` 238; `distrobox-docs` 113;
  `berlinovo_betriebsvereinbarungen` 79.
