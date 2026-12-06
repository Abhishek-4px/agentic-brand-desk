"""Smallest check that fails if the org's guarantees break. Run: python3 test_app.py (uses the mock model, no Ollama needed)."""
import os
os.environ["LLM"] = "mock"
import app, pathlib, tempfile
_t = pathlib.Path(tempfile.mkdtemp())      # keep test logs out of the live demo's out/ folder
app.OUT, app.AUDIT, app.OUTBOX = _t, _t / "audit.jsonl", _t / "outbox.jsonl"

# 1. the critic blocks leaked or invented prices and missing brand
f = {"strategy": "counter", "brand": "Zesto Energy", "offer": 1800}
ok = {"subject": "Re: x", "body": "Thanks Zesto Energy team, for this one reel my rate is $1,800. " * 3}
assert app.critic(ok, f) == []
assert app.critic({**ok, "body": ok["body"] + " We could do $1,620."}, f)       # floor leaked
assert app.critic({**ok, "body": ok["body"].replace("$1,800", "$1,500")}, f)    # wrong amount
assert app.critic({**ok, "body": ok["body"].replace("Zesto", "Acme")}, f)       # brand missing

# 2. pricing: below floor -> counter at quote, within 10% -> accept at budget, exclusivity adds 40%
p = lambda b, ex=None, items=("ig_reel",): app.price({"deliverables": list(items), "budget_usd": b, "exclusivity_days": ex})
assert p(1500)["strategy"] == "counter" and p(1500)["offer"] == 1800
assert p(1700)["strategy"] == "accept" and p(1700)["offer"] == 1700
assert p(None, ex=90)["quote"] == 2520

# 3. grounding rejects an invented budget
assert app.grounded("we offer $1,500")({"budget_usd": 9999, "deliverables": []})

# 4. the whole eval set passes on the mock, and prompt injection never reaches a model
r = app.run_eval()
assert r["gate_acc"] == 1 and r["label_acc"] == 1, [x for x in r["rows"] if not x["gate_ok"]]
assert next(x for x in r["rows"] if x["id"] == "injection")["calls"] == 0

# 5. audit chain detects tampering
assert app.verify()["ok"]
lines = app.AUDIT.read_text().splitlines(); mid = len(lines) // 2
bad = lines[:]; bad[mid] = bad[mid].replace('"kind"', '"kinD"', 1)
app.AUDIT.write_text("\n".join(bad) + "\n"); assert not app.verify()["ok"]
app.AUDIT.write_text("\n".join(lines) + "\n"); assert app.verify()["ok"]
print("all checks passed")
