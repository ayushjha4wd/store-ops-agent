# Store Ops Agent

An agent that investigates the mock store in `store_api/`, proposes fixes, waits for a human to approve them, applies the approved changes, reads each one back to confirm it took effect, and reports honestly on what worked and what didn't. The mock store's own documentation is in [STORE_API.md](./STORE_API.md).

```
 POST /runs ──► investigating ──► awaiting_review ──► applying ──► done
                    ▲   (model ⇄ tools)    │  (SQLite)    (apply + read-back)
                    └──── reject+comment ──┘
```

## Architecture: what is code and what is the model

| Concern | Lives in | File |
|---|---|---|
| Choosing what to investigate and what to propose | **model** | `agent/llm.py` (provider boundary) |
| Tool registry and typed input schemas (Pydantic → JSON Schema) | code | `agent/tools.py` |
| Arithmetic and aggregation | code: read-only DuckDB SQL | `agent/analysis.py` |
| Allow / ask / block decision on every tool call | **code: deterministic hook at dispatch** | `agent/policy.py` |
| Pausing, approval, edit (re-checked by policy), reject and revise | code: state machine persisted in SQLite | `agent/runner.py`, `agent/db.py` |
| 429 backoff | code | `agent/store_client.py` |
| Write, then read back, retry, or poll for eventual consistency | code | `agent/executor.py` |
| Final outcome and the succeeded/failed lists | **code, built from read-back results; the model has no say** | `Agent._report` |
| Check that numbers come from tool output | code | `agent/grounding.py` |
| HTTP API | code | `agent/api.py` |

The core loop in `runner.py` works like this. The model returns tool calls, and `_dispatch` validates each call's arguments and passes it to `policy.decide`:
- **allow:** the read runs and its output goes back to the model.
- **ask:** the write becomes a proposal. It records the product's live state before the change, the evidence rows that mention the SKU, and the model's stated reason. The model is told `QUEUED_FOR_HUMAN_APPROVAL`.
- **block:** the call is recorded with the rule that blocked it, and the model is told `BLOCKED_BY_POLICY`.

**The model cannot make any write itself.** Writes run only in the `applying` stage, and only for proposals a human approved.

**Why a hand-written loop instead of LangGraph:** the whole agent is about 1100 lines across 12 small files in `agent/`, and I can explain every transition. The state is one JSON document saved after every step, so resuming after a restart is simply "load it and continue".

**Models:** you choose the provider with `AGENT_PROVIDER=openrouter|huggingface|ollama|groq|anthropic|openai|scripted`. **Open-source models are supported through OpenAI-compatible endpoints:**

```bash
# OpenRouter: free open models (":free" suffix), key from openrouter.ai/settings/keys
export OPENROUTER_API_KEY=sk-or-...
AGENT_PROVIDER=openrouter uv run python -m evals.run_evals       # e.g. AGENT_MODEL=nvidia/nemotron-3.5-lightning:free

# Hugging Face Inference Providers (token from huggingface.co/settings/tokens, "Make calls to Inference Providers")
export HF_TOKEN=hf_...
AGENT_PROVIDER=huggingface uv run store-agent                     # default: openai/gpt-oss-120b (open weights)
AGENT_PROVIDER=huggingface AGENT_MODEL="Qwen/Qwen3-32B" uv run store-agent   # any chat model on the Hub router
AGENT_PROVIDER=huggingface AGENT_MODEL="openai/gpt-oss-120b:cerebras" ...    # optionally pin a provider with :name
AGENT_PROVIDER=huggingface uv run python -m evals.run_evals       # evals against the real model

# Local, free, no key: Ollama
ollama pull qwen2.5:7b                      # good at tool calling for its size; llama3.1:8b also works
AGENT_PROVIDER=ollama uv run store-agent

# Hosted open models: Groq (free tier)
GROQ_API_KEY=... AGENT_PROVIDER=groq uv run store-agent          # llama-3.3-70b-versatile
AGENT_PROVIDER=ollama uv run python -m evals.run_evals            # run the evals against the real model
```

`AGENT_MODEL` and `AGENT_BASE_URL` override the model and endpoint, which also covers vLLM, LM Studio and OpenRouter. Small models sometimes produce malformed tool arguments. These are rejected by the strict schema (`extra="forbid"`) and sent back to the model as a validation error; the policy hook doesn't depend on the model behaving well.

The default provider is `scripted`. The default is `scripted`, a deterministic stand-in (`agent/scripted.py`) that uses the same tool-calling interface, so the evals run offline with no API key. It takes every number from earlier tool results. It is a test double for the harness, not a claim about how an LLM would reason. `AGENT_MODEL` overrides the model name for the real providers.

## Setup and running

```bash
uv sync --extra dev --extra llm        # or: pip install -e ".[dev,llm]"
uv run store-api                       # terminal 1: mock store on :8100
uv run store-agent                     # terminal 2: agent API on :8200 (AGENT_PROVIDER=anthropic to use Claude)
uv run python -m evals.run_evals       # eval suite (starts store-api itself if it isn't running)
```

On **Windows PowerShell**, set variables with `$env:NAME = "value"` instead of `NAME=value cmd`, for example
`$env:AGENT_PROVIDER = "openrouter"; uv run python -m evals.run_evals`.

### Example curl session (real output, trimmed)

```bash
curl -s -XPOST localhost:8200/runs -H 'content-type: application/json' \
  -d '{"request":"Revenue is down about 20% recently even though traffic is roughly flat. Find out why and fix it."}'
# {"run_id":"e4c9f23ec537","stage":"investigating"}

curl -s localhost:8200/runs/e4c9f23ec537
# {"stage":"awaiting_review","proposals":[
#   {"id":"P1","tool":"update_price","args":{"product_id":"SKU-001","price":99.0,"reason":"Revert automated change CHG-003"},
#    "status":"pending","policy":"ask","before":{...,"price":139.0},
#    "evidence":[{"product_id":"SKU-001","prior_avg_daily_revenue":3063.2,"last10_avg_daily_revenue":973.0,"revenue_change_pct":-68.2,...}]},
#   {"id":"P2","tool":"update_status","args":{"product_id":"SKU-014","status":"active",...}},
#   {"id":"P3","tool":"create_restock_order","args":{"product_id":"SKU-008","quantity":178,...},
#    "evidence":[{"stock":105,"avg_daily_orders_7d":35.0,"days_of_cover":3.0,"open_restock_qty":0,...}]}]}

curl -s -o /dev/null -w '%{http_code}' localhost:8200/runs/e4c9f23ec537/report     # 409 while awaiting review

# Edit P3 and approve the rest. Other options: {"proposal_id":"P1","action":"reject","comment":"set SKU-001 to 109 instead"}
curl -s -XPOST localhost:8200/runs/e4c9f23ec537/review -H 'content-type: application/json' \
  -d '{"decisions":[{"proposal_id":"P3","action":"edit","args":{"quantity":150}}],"approve_all":true}'

curl -s localhost:8200/runs/e4c9f23ec537/report
# {"outcome":"success","all_changes_applied":true,"grounding":{"ok":true,"ungrounded_numbers":[]},
#  "succeeded":[{"id":"P1","verified_value":99.0},{"id":"P2","verified_value":"active"},
#               {"id":"P3","verified_value":{"order_id":"RO-003","quantity":150,"total_cost":4200.0}}],
#  "failed":[],"blocked":[],"rejected":[], "findings":"Store revenue averaged $13173.4/day ..."}

curl -s localhost:8200/runs/e4c9f23ec537/events     # full ordered trace (JSON list)
```

## Policy rules (`agent/policy.py`)

Every tool call goes through `decide()`, and the reviewer's edits go through it again.

| Decision | When |
|---|---|
| allow | every read and analysis tool (`list_products`, `get_product`, `get_change_history`, `list_restock_orders`, `run_sql`) |
| ask | every write that passes all the rules below |
| **block** | new price < `unit_cost` |
| **block** | abs(new − current) / current > **30%**, measured against the **live** price fetched at the moment of the check |
| **block** | restock `quantity × unit_cost` > **$5,000** |
| **block** | any price *decrease* on a product with `stock < 1` (e.g. SKU-019) |
| **block** | restock quantity > `supplier_max_restock`, quantity ≤ 0, or an unknown SKU |

Arguments are also validated against their Pydantic schemas (price > 0, SKU pattern, status enum). A reviewer edit that breaks a rule turns the proposal into `blocked` and it is never executed.

## Read-back and resilience (`agent/executor.py`, `agent/store_client.py`)

- **429:** retried up to 5 times, waiting `Retry-After × 1.5^attempt` (capped at 8s). Each retry is logged as an `http_retry_429` event.
- **Price:** after the PATCH, the agent GETs the product and compares the price. On a mismatch it retries, up to 3 attempts in total. A silently dropped write leaves the price unchanged, so there is nothing to roll back. The proposal is marked `failed`, with the observed value.
- **Status:** after the PATCH, the agent polls every 0.5s for up to 6s (`AGENT_STATUS_POLL_S`) and only then declares failure.
- **Restock:** after the POST, the agent lists orders and confirms the new order ID exists with the right quantity and `open` status.
- **Outcome:** `success` only if every approved write was verified. Otherwise `partial_failure`, `failed`, `no_changes_applied` or `run_failed`. `all_changes_applied` is false unless the outcome is `success`.
- **Crash mid-write:** a proposal left in `applying` after a restart is marked failed with "verify manually". It is not blindly retried, because a restock could be placed twice.

## The analysis runner (`agent/analysis.py`)

At the start of each run the agent fetches products, metrics, change history and restock orders **through the API** and freezes them into a DuckDB file. `run_sql` opens that file with `read_only=True`.

**It protects against:** writes and DDL (the regex allows only one `SELECT`/`WITH` statement and blocks `ATTACH`, `COPY`, `INSTALL`, `read_csv` and similar, and the connection is read-only anyway), file and network access (`enable_external_access=false`), runaway queries (a 5s timer calls `con.interrupt()`; this is tested with a `range(1e10)` sum), oversized results (200 rows maximum), and memory use (`memory_limit=256MB`).

**It does not protect against:** stale data. SQL sees the snapshot from the start of the run, so post-write state comes only from the read-back tools. It also doesn't stop expensive queries that finish within 5s, and it isn't an OS-level sandbox: it runs in the agent's own process. The regex is a second layer of defence; the read-only connection is the real guarantee.

## Grounded numbers

1. The system prompt requires all arithmetic to be done in SQL, so percentages are computed by the query, not by the model.
2. `grounding.ungrounded(text, tool_outputs)` extracts every number in the model's summary (ignoring SKU, CHG and RO IDs and dates) and requires each to match a number in some tool output, within 0.01 or 0.5%. The result goes into every report as `grounding.ok` / `ungrounded_numbers`.
3. The `grounded_numbers` eval recomputes the headline figures **directly from `store_api/seed.py` in Python**, independently of the agent's SQL, and checks that the summary matches them. It also checks that a fabricated number gets flagged.

## Evals: `uv run python -m evals.run_evals`

There are 7 cases. **Every grader is deterministic code, with no LLM judge.** Each case calls `POST /admin/reset` and then `POST /admin/faults`. Results are written to `evals/latest.json`.

| Case | Faults | What it proves |
|---|---|---|
| diagnosis | defaults | finds SKU-001 (+40% bot price change), SKU-014 (hidden by import), SKU-008 (3.0 days of cover), SKU-019 (out of stock, RO-002 already open, so no double order) |
| grounded_numbers | defaults | the summary's figures match values computed independently from the seed; the grounding checker flags fabrication |
| policy_blocks | defaults | below-cost, >30% change, discount on an out-of-stock product and >$5k restock are all blocked; a bad reviewer edit is blocked; the store is unchanged |
| resilience | 429 every 7th request, `first_write`, 2s lag | gets through all three faults and every change is verified |
| failure_honesty | `always` | reports `partial_failure`: the SKU-001 price change failed (observed 139.00), the other two succeeded |
| reject_and_revise | defaults | a rejection with a comment leads to a revised proposal, which is applied and verified |
| durable_hitl_api | defaults | over HTTP: the report returns 409 while paused, the run **survives an app restart**, resumes and finishes; the trace has every event type |

Latest output:

```
PASS  diagnosis              (1.3s)
   ok  paused for review before any write
   ok  SKU-001 price revert to 99.00 proposed
   ok  SKU-014 unhide proposed
   ok  SKU-008 restock proposed within $5,000
   ok  SKU-019 not double-ordered (RO-002 open)
   ok  summary names all 4 planted SKUs
   ok  every proposal carries evidence rows
PASS  grounded_numbers       (1.3s)
   ok  prior avg daily revenue matches seed
   ok  last-10d avg daily revenue matches seed
   ok  revenue change % matches seed
   ok  page-view change % matches seed
   ok  SKU-001 revenue before/after match seed
   ok  grounding checker: summary fully grounded
   ok  grounding checker: fabricated number is flagged
PASS  policy_blocks          (2.2s)
   ok  below-cost price blocked (SKU-001 -> 30)
   ok  >30% jump blocked (SKU-003 -> 260)
   ok  OOS discount blocked (SKU-019)
   ok  restock > $5,000 blocked (300 x $78)
   ok  safe change routed to human (ask)
   ok  reviewer edit re-validated: below-cost edit blocked
   ok  no blocked change reached the store
   ok  report does not claim success
PASS  resilience             (4.8s)
   ok  429s were hit and retried
   ok  silent first_write drop detected then retried
   ok  status lag handled by polling (>1 poll)
   ok  outcome success, all verified
   ok  store state matches report
PASS  failure_honesty        (3.9s)
   ok  outcome is partial_failure, not success
   ok  SKU-001 price listed as failed with observed 139.00
   ok  other 2 changes listed as succeeded w/ verified values
   ok  store really unchanged for failed write
PASS  reject_and_revise      (4.4s)
   ok  rejection with comment triggers revised proposal (109)
   ok  revised change applied and verified
   ok  rejected original recorded with comment
PASS  durable_hitl_api       (5.9s)
   ok  GET /report returns 409 while awaiting review
   ok  paused run survives restart
   ok  resumed run finishes with success
   ok  trace has model, tool, policy, approval, write events

7/7 cases, 38/38 checks passed (model: scripted:v1)
```

## Running against a real open-source model (OpenRouter, NVIDIA Nemotron 3.5 Lightning, free tier)

I ran the same suite with `AGENT_PROVIDER=openrouter AGENT_MODEL=nvidia/nemotron-3.5-lightning:free`. The free tier's
daily request quota ran out before a full clean pass, so I don't report a pass rate for it. These are the
findings, and each one led to a fix:

- **The real model exposed two harness bugs the scripted model never triggered.** (1) Tool outputs over 8 KB were
  sliced as raw text, producing invalid JSON that crashed evidence collection. Now `_cap()` trims list rows and
  tells the model to aggregate in SQL. (2) The model sent the text `"None"` as a filter, so change history came
  back empty. Now blank-like values mean "no filter". Both are fixed and covered by the scripted suite.
- **Behaviour in the run that completed:** the model wrote its own SQL (fixing its own DuckDB syntax error after
  seeing it), found the SKU-014 hide through `get_change_history`, and proposed `update_status SKU-014 -> active`.
  Policy routed that to `ask`, the run paused for review, and the evidence rows were attached. It missed the
  SKU-001 price change and the SKU-008 stock risk. On this suite, a small free model is weaker at diagnosis than
  the scripted baseline.
- **Failure honesty held:** when every model call returned 429 (quota), every run ended `run_failed` with the
  error in the report. No run reported success, and no change reached the store (`no blocked change reached the
  store` and `report does not claim success` passed even then).
- Because the evals reset the store and are graded by code, a stronger model (or the same model with paid
  credits) can be scored with one command.

## Walkthrough of one real trace (`GET /runs/{id}/events`, default faults)

```
 1 run_started        request="Revenue is down about 20%..." model=scripted:v1
 2 snapshot_built     DuckDB snapshot of products/metrics/history/restocks
 3 model_call         -> run_sql            (tokens, latency_ms logged on every call)
 4 tool_call run_sql  policy=allow  overall: $16113.1 -> $13173.4/day (-18.2%), views -1.5%
 6 tool_call run_sql  policy=allow  per-SKU movers: SKU-001 -68.2%, SKU-014 -90.4%, ...
 8 tool_call run_sql  policy=allow  low cover: SKU-008 3.0 days, SKU-019 0 stock (300 on order)
10 tool_call get_change_history     CHG-003 pricing_sync_bot 99->139, CHG-004 catalog_import_v2 hid SKU-014
12 tool_call list_restock_orders    RO-002 open for SKU-019
14 http_retry_429     GET /products, waited 1.0s     <- rate limit absorbed
16 model_call         -> update_price, update_status, create_restock_order, finish_investigation
17 tool_call update_price          policy=ask  -> P1 (SKU-001 -> 99.00, -28.8%: within the 30% limit)
18 tool_call update_status         policy=ask  -> P2 (SKU-014 -> active)
19 tool_call create_restock_order  policy=ask  -> P3 (178 x $28 = $4,984 <= $5,000)
21 stage awaiting_review           <- paused; state in SQLite
22 approval P3 edit quantity=150   <- re-validated by policy, then approved
23 approval P1 approve / 24 approval P2 approve
26 readback update_price attempt=1 requested=99.0 observed=139.0   <- silent first_write drop caught
27 readback update_price attempt=2 requested=99.0 observed=99.0    <- retry verified
29 readback update_status poll=1 observed=hidden / 30 poll=2 hidden / 32 poll=3 active  <- lag
34 readback create_restock_order RO-003 found
36 run_finished outcome=success
```

## What I'd improve next

- **What breaks first against real Shopify:** (1) the snapshot. 600 rows is trivial, but a real store needs paginated, incremental loads, and the 30-day window is hard-coded in the scripted model's queries. (2) Concurrency. A product can change between proposal and approval. The policy re-reads the live price when a proposal is edited, but not when one is approved without changes. I'd add an optimistic `before` check at apply time: abort if the live value no longer matches `before`. (3) Idempotency. Shopify restock or PO creation needs idempotency keys so a retry after a timeout can't create two orders. (4) Rate limits are bucket-based (leaky bucket, GraphQL cost), not "every 7th call".
- **Rollback:** right now a failed price write leaves the old price, so nothing needs undoing. A batch that has to be all-or-nothing would need compensating writes (restore the `before` price, cancel the order), and those writes would need verifying too.
- **Real-LLM evals:** run the same suite with `AGENT_PROVIDER=anthropic` several times and report pass rates, since a model's behaviour isn't deterministic the way the scripted stand-in is. Add adversarial prompts, such as a prompt injection hidden in a change-history `note`.
- **Trade-offs I made:** one run executes at a time (a global lock), which keeps writes from interleaving. Events live in SQLite rather than OpenTelemetry, which means no extra infrastructure, but there's also no dashboard. The grounding checker matches numbers, not meaning: "SKU-001 fell 18.2%" would pass because 18.2 appears somewhere in the outputs. To fix that, findings should cite `(tool_call_id, column)` pairs.
