"""Eval harness for the GenAI Document Q&A Agent.

Checks the graph end to end on gold cases: intent classification,
TF-IDF retrieval accuracy, grounding, the hallucination-refusal gate,
the low-confidence human-review queue, structured output, the audit
trail, and the TF-IDF maths itself. Prints PASS/FAIL per check and
exits non-zero if anything fails.
"""
import math
import sys

from main import (CONFIG, GATE_THRESHOLD, IDF, build_idf, classify, draft,
                  gate, load, retrieve, run_agent, tokenize)

CHECKS = []


def check(name, ok, detail=""):
    CHECKS.append((name, ok, detail))
    print("%s %s %s" % ("PASS" if ok else "FAIL", name,
                        ("— " + detail) if detail else ""))


def main():
    kb = load("kb.json")
    queries = {q["id"]: q for q in load("queries.json")}

    # 1. Intent classification on the gold set.
    gold_intent = {"Q-201": "policy", "Q-202": "definition",
                   "Q-203": "how-to", "Q-204": "comparison",
                   "Q-205": "how-to", "Q-206": "policy",
                   "Q-207": "definition", "Q-208": "definition"}
    for qid, want in gold_intent.items():
        got = classify(queries[qid])
        check("intent %s == %s" % (qid, want), got == want, "got %s" % got)

    # 2. TF-IDF retrieval returns the right article first.
    gold_kb = {"Q-201": "KB-04", "Q-202": "KB-02", "Q-203": "KB-03",
               "Q-204": "KB-04", "Q-205": "KB-07", "Q-206": "KB-06",
               "Q-207": "KB-05", "Q-208": "KB-08"}
    for qid, want in gold_kb.items():
        top = retrieve(queries[qid], kb)[0]
        check("retrieve %s -> %s" % (qid, want),
              top[0]["id"] == want, "got %s (score %.2f)"
              % (top[0]["id"], top[1]))

    # 3. A clear, well-grounded query is answered with structured output.
    r = run_agent(queries["Q-201"], kb)
    check("clear query answered",
          r["outcome"]["status"] == "answered")
    check("answer cites the KB source",
          "KB-04" in r["sources"] and "21 days" in r["answer"])
    check("clear query confidence clears the gate",
          r["confidence"] >= GATE_THRESHOLD, "conf %.2f" % r["confidence"])
    check("structured output has all fields",
          all(k in r for k in ("answer", "sources", "confidence",
                               "top_score", "audit_log", "outcome")))

    # 4. Grounding / hallucination refusal: a question with no matching
    #    KB article must NOT be answered from thin air — it is refused
    #    and queued for a human.
    mystery = {"id": "Q-999", "text": "What is the refund policy for the "
               "office coffee machine subscription?"}
    r = run_agent(mystery, kb)
    check("unknown topic queued for human review",
          r["outcome"]["status"] == "queued-for-human-review",
          "got %s" % r["outcome"]["status"])
    check("unknown topic never auto-approved",
          r["outcome"]["approved_by"] is None)
    check("refusal cites no KB source", r["sources"] == [])
    check("refusal says it will not guess",
          "won't guess" in r["answer"])
    check("refusal marks the answer ungrounded",
          "grounded=False" in " ".join(r["audit_log"]))

    # 5. Gibberish and empty questions are refused, never answered.
    gibberish = {"id": "Q-998", "text": "asdf qwer zxcv blorp"}
    r = run_agent(gibberish, kb)
    check("gibberish queued for human review",
          r["outcome"]["status"] == "queued-for-human-review")
    check("gibberish cites no source", r["sources"] == [])
    empty = {"id": "Q-997", "text": ""}
    r = run_agent(empty, kb)
    check("empty query queued for human review",
          r["outcome"]["status"] == "queued-for-human-review")

    # 6. Weak overlap: a real question with a thin KB match gets a
    #    hedged draft and is queued for a human — never auto-answered.
    weak = {"id": "Q-996", "text": "What is the policy for working "
            "from home on Mondays?"}
    r = run_agent(weak, kb)
    check("weak-overlap query queued for human review",
          r["outcome"]["status"] == "queued-for-human-review",
          "got %s (score %.2f)" % (r["outcome"]["status"], r["top_score"]))
    check("weak-overlap draft still cites its source",
          len(r["sources"]) == 1)
    check("weak-overlap draft flags low confidence",
          "not confident enough" in r["answer"])

    # 7. The gate itself: a 0.62-confidence draft is never auto-approved,
    #    a 0.88-confidence draft is.
    check("gate holds a 0.62-confidence draft",
          gate({"confidence": 0.62, "answer": "x"})["status"]
          == "queued-for-human-review")
    check("gate answers a 0.88-confidence draft",
          gate({"confidence": 0.88, "answer": "x"})["status"] == "answered")

    # 8. TF-IDF maths: a rare term weighs more than a common one, and
    #    the IDF table is built from the KB itself.
    check("rare term IDF > common term IDF",
          IDF.get("mfa", 0) > IDF.get("policy", 0),
          "idf(mfa)=%.2f idf(policy)=%.2f"
          % (IDF.get("mfa", 0), IDF.get("policy", 0)))
    check("IDF matches ln(N/df)",
          abs(IDF.get("leave", 0) - math.log(8 / 1)) < 0.01,
          "idf(leave)=%.2f" % IDF.get("leave", 0))
    check("stemmer maps dinners to dinner",
          "dinner" in tokenize("client dinners"))

    # 9. Every run produces a full audit log (one entry per graph node).
    r = run_agent(queries["Q-203"], kb)
    check("audit log covers all 4 nodes", len(r["audit_log"]) == 4,
          "%d entries" % len(r["audit_log"]))
    check("audit log records the gate decision",
          any(l.startswith("gate:") for l in r["audit_log"]))
    check("audit log records the retrieval decision",
          any(l.startswith("retrieve:") for l in r["audit_log"]))

    # 10. Config-driven deployment seam: gate comes from config.
    check("gate threshold comes from config", GATE_THRESHOLD == 0.70,
          "got %s" % GATE_THRESHOLD)
    check("top_k comes from config", CONFIG.get("top_k") == 2)

    failed = [c for c in CHECKS if not c[1]]
    print("\n%d/%d checks passed." % (len(CHECKS) - len(failed), len(CHECKS)))
    if failed:
        print("FAILED: %s" % ", ".join(c[0] for c in failed))
        sys.exit(1)
    print("ALL PASS")


if __name__ == "__main__":
    main()
