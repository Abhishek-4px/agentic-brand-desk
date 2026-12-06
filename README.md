# Brand-Deal Desk: a small agentic organisation

One business function run end to end by agents: an inbound sponsorship email arrives, the org triages it, researches the brand, prices the deal, drafts a reply, checks it, and then either sends it, queues it for a human, or drops it. It is a demo on a synthetic inbox, not a production deployment.

## Run

```bash
cd agentic-brand-desk
python3 app.py            # dashboard on http://127.0.0.1:4178 (uses Ollama qwen3.5:4b if it is running)
LLM=mock python3 app.py   # deterministic stand-in model, no Ollama needed
python3 app.py eval       # 11 labelled emails, prints label and gate accuracy
python3 test_app.py       # fast self-check (critic, pricing, grounding, injection, audit tamper)
```

Python stdlib only. `MODEL=qwen3.5:9b python3 app.py` to try another local model.

## Design

```
guard -> triage -> research -> pricing -> writer <-> critic -> policy gate -> executor
rules    LLM       tool        tool       LLM        rules     rules         code
```

Only two of the eight nodes call a model. The rest are ordinary code, on purpose: the model reads and writes, code decides and acts.

| Reliability measure | Where |
|---|---|
| Every model answer is JSON, checked against a schema; a bad answer is retried with the error shown to the model (3 tries) | `ask()` |
| Grounding: a budget or exclusivity term the model extracts must literally appear in the email | `grounded()` |
| The model never does maths: prices come from a rate-card tool | `price()` |
| The model never writes a commitment: the sentence stating the amount is built by code and the model only wraps it in tone | `key_sentence` |
| A separate rule-based critic checks each draft (amounts, brand named, length, banned phrases, no price floor leaked) and sends it back up to 3 times | `critic()` |
| Policy gate decides auto-send, human review or drop from explicit rules, not from the model's opinion | `decide()` |
| Only `send()` touches the outside world, with an idempotency key (no duplicate sends) | `send()` |
| Per-email LLM-call budget (8); any failure or exhaustion escalates to a human instead of crashing | `process()` |
| Prompt-injection pattern scan quarantines an email before any model sees it | `guard` |
| Kill switch halts all sending | dashboard toggle |
| Append-only audit log, hash-chained so an edit is detectable | `out/audit.jsonl`, Verify button |
| Eval set run as a dry run (nothing sent) | `python3 app.py eval` |

Policy (in `data.json`): auto-send up to $4,000 for known brands; always a human for unknown brand, exclusivity, legal terms, value over the limit, a flagged injection, or a draft the critic rejects 3 times; always drop spam and blocklisted brands.

## Results (qwen3.5:4b on an M-series Mac, local)

| Run | Gate correct | Label correct | LLM calls |
|---|---|---|---|
| First run | 9/11 (82%) | 11/11 | 26 |
| After prompt fixes | 11/11 | 11/11 | 18 |

What the first run showed: the writer did not name the brand and left out the amount, the critic rejected those drafts three times, and the gate escalated both emails to a human. Nothing flawed was sent. I then fixed the writer prompt, and moved the greeting and the commitment sentence into code. The raw files are in `results/`.

## Honest limits

- The 11 emails are synthetic and the prompts were tuned on them, so the eval is a regression test, not a benchmark.
- The injection guard is a regex, so it only catches known phrasings. The real defence is structural: no model holds a tool that acts; only `send()` does, and only through the policy gate.
- "Sending" writes to `out/outbox.jsonl`. There is no real email integration, CRM or payment step.
- The audit log is tamper-evident, not tamper-proof: someone who rewrites the whole file and recomputes every hash can still fake it. Anchor the last hash somewhere external for that.
- Runs live in memory (restarting the server clears the dashboard; the audit log stays).
