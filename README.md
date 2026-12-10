# GenAI Document Q&A Agent

Built by Amit Sahu (Bengaluru, India — available full-time now) as a working example of the kind of generative-AI system a Gen AI Developer ships: messy natural-language questions, turned into grounded, evaluated answers.

## The problem
Employees ask the same questions again and again — leave rules, expense limits, password resets, travel approvals — and the answers live in documents nobody reads. A chatbot that answers from thin air is worse than no chatbot: it invents policy. The job is an agent that retrieves the real document, answers only from what it found, and knows when to hand off to a human.

## What this does
A multi-step agent graph, implemented in stdlib-only Python (no API keys needed). The graph is:

```
classify → retrieve → draft → gate
   classify: intent — definition / how-to / comparison / policy
   retrieve: TF-IDF retrieval over the document KB (term frequency ×
             inverse document frequency, plus tag matches)
   draft:    grounded answer citing the source document
   gate:     grounded + confidence ≥ 0.70 → answer sent
             anything else → human review queue (nothing sent)
```

- **Classify:** intent classification for every question, so the answer shape matches what was asked.
- **Retrieve:** plain TF-IDF scoring over 8 internal documents — the same maths that underpins classic NLP retrieval and embedding search. Rare terms weigh more than common ones.
- **Draft:** the answer quotes the retrieved document and cites its source ID. A deterministic mock stands in where a real LLM API would plug in (marked `LLM_SEAM` in the code); swap that function for a GPT-style model call and nothing else changes.
- **Gate:** a confident, grounded answer is sent. A weak match gets a hedged draft and goes to a human reviewer. A question with no relevant document is refused outright — the agent says it won't guess and escalates, instead of hallucinating policy.
- **Audit log:** every graph node logs its decision, so any answer can be traced back to the document and the score that produced it.

On the 8 sample questions in `data/`: all 8 answered from the right document with sources cited; unknown topics, gibberish and empty questions are refused and queued for a human.

## Run it
```bash
python3 main.py        # demo on the sample questions in data/
python3 eval.py        # runs the checks and prints a pass/fail report
```

Eval checks (41): intent classification on the 8-question gold set, TF-IDF retrieval accuracy (right document first, all 8), grounding and source citation, the hallucination-refusal gate (unknown topic, gibberish, empty input), the low-confidence human-review queue, the gate itself, the TF-IDF maths (IDF ordering, ln(N/df) values, stemming), a full 4-node audit log, and config-driven deployment.

## How it maps to the Gen AI Developer Associate role
| Posting requirement | Where it is shown here |
|---|---|
| Python (preferred) | The whole agent is Python, stdlib only |
| ML concepts | TF-IDF retrieval, confidence scoring, precision-style evals |
| NLP | Intent classification, tokenisation, light stemming, stopword handling |
| Generative AI models such as GPT | Mock LLM seam with the exact input/output shape of a GPT-style call; grounded generation, no hallucination |
| Maths foundations | IDF = ln(N/df), TF-IDF scoring, confidence thresholds — all verified by eval checks |
| Build and evaluate GenAI systems | 41-check eval harness: retrieval accuracy, grounding, refusal behaviour, audit trail |

## Push it to GitHub
```bash
cd genai-document-qa-agent
git init
git add .
git commit -m "Initial commit: GenAI Document Q&A Agent"
git branch -M main
git remote add origin https://github.com/zach-1o/genai-document-qa-agent.git
git push -u origin main
```
Repo name: `genai-document-qa-agent` — create it on github.com/zach-1o first (empty repo, no README).
