# AML Graph Investigator

Graph-based anti-money-laundering detection with a read-only, citation-checked investigator, built and evaluated on the IBM synthetic AML dataset.

> **Status:** everything described here is built, tested (281 tests) and measured. The LLM agent has been run on all 200 evaluation alerts using `openai.gpt-oss-120b` through Bedrock's OpenAI-compatible endpoint, because the account has no access to GPT-6 Astra or the Anthropic models (an organisation policy blocks them). The result is that this open-weight model does **not** beat the deterministic investigator. The LLM judge has not been run: it needs 50 human labels first.

## Purpose

Transaction monitoring produces far more alerts than analysts can read. On this dataset the classifier's alerts are about 11% genuine. For each alert an analyst has to rebuild what happened from raw transfers, decide whether the pattern is real, and write it up. Two things make the obvious fix, "let an LLM do it", hard to accept in a bank:

- an LLM can state facts that are not in the data, and
- an LLM that can query a database can be steered by text stored in it, and can read or change far more than it needs.

This project asks: **can a graph-based detection system and an LLM investigator be built so that a model validator can verify what it does?** That means leakage-free evaluation, a tool layer that is safe by construction, every factual claim checked against the database, and documentation written the way UK banks expect under PRA SS1/23. It is a portfolio and validation exercise on synthetic data, not a production system.

## Outcome

| area | result |
|---|---|
| Graph | 5.08M transfers and 515k accounts in Neo4j 5 Enterprise with GDS; stable transaction ids; two database roles, one strictly read-only (tested against writes, schema changes and procedure calls) |
| Account classifier | Time-based split, graph features rebuilt at every snapshot from edges before the cutoff. Adding graph features to transaction features raises test PR-AUC from 0.293 to 0.344, **+0.051 [0.038, 0.065]**. A variant without the embeddings is better still (0.358), so that one scores the alerts |
| Operating point | Top 0.1% of accounts (495 alerts): 22% recall at 68% precision. Top 1%: 49% recall at 15% precision. 80% of test positives are accounts that were never positive earlier, and the gain holds on them |
| Laundering patterns | Five parameterised Cypher queries. Scatter-gather and gather-scatter are precise on the test period (100% on 4 matches, 83% on 6; gather-scatter falls to 43% over all periods) but miss about half the attempts. Fan-in and fan-out are common in ordinary traffic and are weak evidence on their own (under 1% precision for fan-in) |
| Investigator (no LLM) | On 200 test alerts the deterministic investigator's cited ids, amounts, dates and parties all match the database (100%, by construction). Recommendation accuracy is 47% strict and 78% when it commits, on 60% of alerts. It is conservative: 26 of 100 true positives are wrongly closed |
| Safety of the tool layer | Five tools, no free-text input, all Cypher fixed, data horizon set by the server, database text fenced as untrusted. 276 tests, including prompt-injection cases |
| LLM agent (gpt-oss-120b, 200 alerts) | Cited transaction ids are valid 100% of the time. Stated amounts, dates and counts match the database 91.6% (amounts 90.8%, counts 62.5%), and only 40% of reports have no contradicted or unsupported sentence. Strict recommendation accuracy 43.0% against 47.0% for the deterministic investigator (paired difference -4.0 points, CI -7.0 to -1.0). It names the right typology on 11 of 100 true positives. About 46k input and 8k output tokens and 45 s per alert, 5 of 200 runs failed. See the section below |
| Not yet done | The LLM judge (needs your 50 labels), a stronger model (Astra or Claude, blocked by account access), and prices for gpt-oss-120b |

What the numbers do not say: the data are synthetic, the classifier leans on payment format (ACH carries 87% of the laundering, a generator artefact), 38% of laundering has no typology label, and three typologies (bipartite, stack, random) have no detector. Full list in [`docs/model_document.md`](docs/model_document.md) section 6.

## Approach

```mermaid
flowchart LR
  K[IBM HI-Small CSVs] --> N[(Neo4j 5 Enterprise + GDS)]
  N -- "per-snapshot projections,<br/>edges before cutoff only" --> F[Tabular + graph features]
  F --> M[LightGBM models A, B, C, D]
  M --> S[Scores + SHAP, no labels]
  N -- "agent_reader<br/>read-only role" --> T[MCP server: 5 tools<br/>validated inputs, as-of ceiling,<br/>untrusted-text fencing, audit log]
  S --> T
  T --> TI[Deterministic investigator]
  T --> AG[LLM agent on Bedrock<br/>12 tool calls, timeout]
  TI --> R[Case report]
  AG --> R
  R --> CC[Citation checker<br/>every fact vs Neo4j]
  CC --> UI[Analyst UI: queue, graph,<br/>verified summary, decision]
  R --> EV[200-alert evaluation]
  EV --> J[LLM judge, gated by kappa]
```

1. **Snapshots, not random splits.** Every day at 00:00 the system scores accounts active in the previous 24 hours, using only edges before that time. Train is Sep 2 to 7, validation Sep 8 and 9, test Sep 10 and 11. Tests rebuild each feature family from data that contains, or has had altered, everything after the cutoff and require identical results, with negative controls proving the tests can fail.
2. **Detection in layers.** Fixed Cypher queries find five laundering shapes; GDS adds component, community, PageRank, degree and embedding features; LightGBM scores accounts; SHAP explains each score.
3. **An investigator that cannot do much.** It reaches the database only through five read-only tools. No tool accepts a query, all Cypher is a constant, the database role is read-only, the alert time is a server setting the model cannot move, and free text from the database is fenced as untrusted data. Details: [`docs/tool_layer_design.md`](docs/tool_layer_design.md).
4. **Every claim is checked.** After a case report is written, a deterministic checker confirms every cited transaction exists and was visible at the alert time, and that each stated amount, currency, date, account, payment format and count matches it. Unsupported sentences are stripped. Only claims it cannot read off the records go to a model.
5. **A baseline before the LLM.** A deterministic investigator uses the same tools and produces the same report. It runs the whole system today, and it is the bar the LLM has to beat to justify its cost.
6. **Honest evaluation.** 200 test alerts (100 true positives across eight typologies, 100 false positives), accuracy against the patterns file and account labels, with confidence intervals, a paired comparison between investigators, and cost and latency per alert.

## The LLM as a fast evaluator, and what it costs

An LLM appears in four places: the investigator agent, a one-call baseline, an occasional semantic citation check, and a **judge** that scores each case summary on five yes/no items (grounded, complete, sound typology reasoning, no speculation stated as fact, useful).

The judge is the quick evaluator. Human rating is the slow part of evaluating summaries: at about three minutes each (my assumption), 400 summaries is about 20 hours. A judge can read them in minutes for a few dollars. It is only trusted if it agrees with a person:

- you label 50 summaries in the app's labelling page;
- the judge rates the same 50;
- Cohen's kappa must be **at least 0.6 on every item**, with at least 30 summaries rated by both;
- if not, the report says the judge was **not used**, and no judge result is reported.

### What the agent run showed

All figures are from `eval/results/` on the same 200 alerts (100 true positives, 100 false positives), model `openai.gpt-oss-120b`, no prices available for it.

| | deterministic | one-call baseline | tool-using agent |
|---|---|---|---|
| Runs completed | 200 | 197 | 195 |
| Stated amounts, dates, counts that match | 100% | 94.4% | 91.6% |
| Reports with no contradicted or unsupported sentence | 100% | 5.1% | 40.5% |
| Strict recommendation accuracy | 47% | 7.5% | 43% |
| Tokens per alert (in / out) | 0 | 4.7k / 2.7k | 46k / 8k |
| Median latency | 0.1 s | 10 s | 45 s |

The agent beats the one-call baseline by a wide margin but not the deterministic investigator, which already encodes the typology rules the agent is given in its prompt. The agent leaves most true positives as "needs more information" and closes 23 of 100, and its prose is checkable but often not checked clean: count claims match only 62.5%. The measured tokens are close to the forecast input (50k) and more than double the output (3k). Whether a stronger model changes this is untested.

### Pricing forecast

These are forecasts. The token counts are my estimates (the agent has not run) and the prices are those shown on the model catalogue page the project owner shared. Check them with the provider. Sonnet 5.x is missing because its price was not shown. After the first 10-alert run the estimates are replaced by measured tokens.

| model (USD per 1M tokens, in / out) | 200-alert evaluation (low – base – high) | one investigated alert (base) | 200 alerts a day for a month (base) |
|---|---|---|---|
| GPT-6.1 Sol (2.20 / 11.00) | $26 – $40 – $74 | $0.15 | $902 |
| Claude Opus 5.5 (4.00 / 20.00) | $48 – $73 – $134 | $0.27 | $1,640 |
| Claude Opus 5 (5.00 / 25.00) | $60 – $92 – $168 | $0.34 | $2,050 |

Basis: the agent uses about 50,000 input and 3,000 output tokens per alert at the base case, because each turn re-sends the conversation. The evaluation line covers the agent, the one-call baseline, semantic checks, and the judge on 400 summaries. The judge on 400 summaries is about $3 to $7 of it. The full assumptions, breakdown and monthly volumes are in [`docs/cost_forecast.md`](docs/cost_forecast.md), which `python scripts/cost_forecast.py` regenerates.

How the cost stays contained:
- **Staged runs.** A 10-alert trial comes first (about one twentieth of the agent line), with measured tokens and cost reported before the full 200.
- **Tiering.** The deterministic investigator handles the whole queue at no model cost. The LLM is used on a ranked subset. On this dataset the 1% budget produced about 3,700 alerts a day, and sending all of them to the agent would cost thousands of dollars a month on any model above.
- **Other levers.** Prompt caching, a smaller model for the judge, and judging a 10% sample in steady state.

The LLM earns a place only if it clearly beats the deterministic investigator and the one-call baseline on the evaluation. The report states that comparison with intervals and the extra cost next to it.

## Quick start

Needs Python 3.12, Docker with Compose, and about 20 GB of disk. Neo4j Enterprise runs under Neo4j's evaluation licence; read its terms before using it beyond evaluation.

```bash
cp .env.example .env                 # set three strong passwords
pip install -e ".[dev,ml,serve,agent]"

# data (Kaggle: ealtman2019/ibm-transactions-for-anti-money-laundering-aml) into data/raw/:
#   HI-Small_Trans.csv  HI-Small_Patterns.txt  HI-Small_accounts.csv
make data up load users indexes      # tables, Neo4j + GDS, bulk import, roles and indexes
python scripts/build_features.py     # about 45 min
python scripts/train_models.py       # about 20 min
python scripts/export_model_c.py     # label-free score artifacts for the tool server

docker compose up --build            # neo4j, mcp-server :8765, api :8000, ui :8501
make eval                            # 200 alerts with the deterministic investigator, no model needed
make test
```

The UI is at http://localhost:8501: an alert queue, a case view with per-sentence verification and clickable transaction citations, an evidence graph, model score drivers, approve / reject / escalate, and a rubric labelling page. The API and MCP service have no authentication and are bound to localhost; do not expose them.

When you have model access, set `AML_AGENT_MODEL`, `AWS_REGION` and AWS credentials, and the price variables in `.env.example`, then run `make eval-llm` (adds the one-call baseline and the agent) and, after labelling, `make judge`.

## Repository

```
src/aml/    graph/ (queries)  features/  models/  mcp_server/  investigator/  agent/  evaluation/  app/  ui/
scripts/    data prep, feature build, training, evaluation, judge, cost forecast
tests/      276 tests (leakage, role permissions, injection, citation checker, API, UI, metrics)
docs/       model document, evaluation reports, cost forecast, worked investigations, tool-layer design, screenshots
```

- [`docs/model_document.md`](docs/model_document.md): purpose, data, methods, every result with intervals, limitations, monitoring plan, human oversight, and a log of defects found and fixed.
- [`docs/worked_investigations.md`](docs/worked_investigations.md): three real alerts, including one the system gets wrong.
- [`docs/model_eval.md`](docs/model_eval.md), [`docs/typology_eval.md`](docs/typology_eval.md), [`docs/cost_forecast.md`](docs/cost_forecast.md).
