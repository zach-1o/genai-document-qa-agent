"""GenAI Document Q&A Agent — grounded RAG question answering over
internal documents, with NLP intent classification, TF-IDF retrieval
and a confidence gate.

A multi-step agent graph, written in stdlib-only Python (no API keys,
no framework dependencies). The graph is:

    classify -> retrieve (TF-IDF over the document KB) -> draft
        -> gate
       gate: grounded + confidence >= 0.70 -> answer sent
             anything else -> human review queue (nothing sent)

The agent answers employee questions from a knowledge base of internal
documents. Every answer is grounded in a retrieved document and cites
its source. When the KB has nothing relevant, the agent refuses and
escalates instead of hallucinating an answer.

A deterministic mock stands in where a real LLM API would plug in
(marked LLM_SEAM); swap that function for a GPT-style model call and
nothing else changes. The retrieval step uses plain TF-IDF scoring
(term frequency x inverse document frequency) over the KB — the same
maths that underpins classic NLP retrieval and embedding search.

Run:  python3 main.py     # demo on data/queries.json
      python3 eval.py     # runs the checks and prints a pass/fail report
"""
import json
import math
import os
import re

BASE = os.path.dirname(os.path.abspath(__file__))
STOP = set("the a an and or of to in on for with is it i my me please how do "
           "can you what why when where should would could this that there "
           "here are am be been so if get per does say about".split())

# ---------------------------------------------------------------- config
def load_config():
    with open(os.path.join(BASE, "config.json")) as f:
        return json.load(f)

CONFIG = load_config()
GATE_THRESHOLD = CONFIG.get("confidence_gate", 0.70)
TOP_K = CONFIG.get("top_k", 2)

# ---------------------------------------------------------------- text utils
def stem(word):
    """Light stemming: strip a trailing 's' (dinners -> dinner)."""
    if len(word) > 3 and word.endswith("s") and not word.endswith("ss"):
        return word[:-1]
    return word

def tokenize(text):
    return [stem(w) for w in re.findall(r"[a-z0-9]+", text.lower())
            if w not in STOP]

def load(name):
    with open(os.path.join(BASE, "data", name)) as f:
        return json.load(f)

KB = load("kb.json")

def doc_tokens(article):
    return tokenize(article["title"] + " " + article["body"])

def build_idf(kb):
    """Inverse document frequency per term: ln(N / docs containing it)."""
    n = len(kb)
    df = {}
    for art in kb:
        for tok in set(doc_tokens(art)):
            df[tok] = df.get(tok, 0) + 1
    return {tok: math.log(n / count) for tok, count in df.items()}

IDF = build_idf(KB)

# ---------------------------------------------------------------- LLM seam
def llm_seam(prompt):
    """Deterministic stand-in for an LLM call. Replace with a real
    GPT-style API call — same input, same output shape."""
    text = prompt.lower()
    if "difference between" in text:
        return "comparison"
    if "how do i" in text or "how to" in text:
        return "how-to"
    if "what is the" in text or "what is" in text:
        return "definition"
    return "policy"

# ---------------------------------------------------------------- graph nodes
def classify(query):
    """Node 1: intent classification via the LLM seam."""
    return llm_seam(query["text"])

def retrieve(query, kb, top_n=TOP_K):
    """Node 2: TF-IDF retrieval over the knowledge base.
    Score = sum(tf * idf) over query terms + 2 per matching tag.
    Returns [(article, score)] ranked best first."""
    words = tokenize(query["text"])
    scored = []
    for art in kb:
        toks = doc_tokens(art)
        tf = {}
        for tok in toks:
            tf[tok] = tf.get(tok, 0) + 1
        score = sum(tf.get(w, 0) * IDF.get(w, 0.0) for w in words)
        tags = set(t.lower() for t in art["tags"])
        score += 2 * len(set(words) & tags)
        scored.append((art, round(score, 2)))
    scored.sort(key=lambda p: -p[1])
    return scored[:top_n]

def draft(query, intent, ranked):
    """Node 3: draft a grounded answer from the top retrieved article.
    With no relevant article (score < 3) it refuses and escalates
    instead of inventing an answer."""
    top, score = ranked[0]
    if score < 3:
        return {
            "answer": ("I can't answer that from the documents I have "
                       "access to, so I won't guess. I have passed your "
                       "question to a human reviewer."),
            "sources": [], "confidence": 0.30, "grounded": False,
        }
    confidence = 0.88 if score >= 5 else 0.62
    answer = ("Based on '%s': %s" % (top["title"], top["body"]))
    if confidence < GATE_THRESHOLD:
        answer += (" Note: this is my best match, but I am not confident "
                   "enough to answer on my own — a human reviewer will "
                   "check it.")
    return {
        "answer": answer,
        "sources": [top["id"]],
        "confidence": confidence,
        "grounded": True,
    }

def gate(draft_out):
    """Node 4: confidence gate. Low confidence -> human review queue."""
    if draft_out["confidence"] >= GATE_THRESHOLD:
        return {"status": "answered", "reply": draft_out["answer"],
                "approved_by": "agent (high confidence)"}
    return {"status": "queued-for-human-review",
            "reply": draft_out["answer"], "approved_by": None}

def run_agent(query, kb):
    """Run the full graph for one query; every step is audit-logged."""
    log = []
    intent = classify(query)
    log.append("classify: intent=%s" % intent)
    ranked = retrieve(query, kb)
    log.append("retrieve: top=%s score=%.2f"
               % (ranked[0][0]["id"], ranked[0][1]))
    out = draft(query, intent, ranked)
    log.append("draft: confidence=%.2f sources=%s grounded=%s"
               % (out["confidence"], ",".join(out["sources"]) or "none",
                  out["grounded"]))
    outcome = gate(out)
    log.append("gate: status=%s" % outcome["status"])
    return {"query": query["id"], "intent": intent,
            "kb_article": ranked[0][0]["id"] if ranked[0][1] >= 3 else None,
            "top_score": ranked[0][1],
            "answer": out["answer"], "sources": out["sources"],
            "confidence": round(out["confidence"], 2),
            "outcome": outcome, "audit_log": log}

def main():
    queries = load("queries.json")
    print("GenAI Document Q&A agent — gate %.2f, %d KB articles"
          % (GATE_THRESHOLD, len(KB)))
    for q in queries:
        r = run_agent(q, KB)
        print("== %s (%s) -> %s [conf %.2f, kb %s, score %.2f]" % (
            r["query"], r["intent"], r["outcome"]["status"],
            r["confidence"], r["kb_article"], r["top_score"]))
        print("   answer: %s" % r["answer"][:160])
        for line in r["audit_log"]:
            print("   log: %s" % line)

if __name__ == "__main__":
    main()
