# Customer Comment Triage App

A small web application that takes a new customer-support comment and recommends **AI_HANDLE** or **HUMAN_HANDLE**. Its binary classifier is trained on the repository's 150 manually curated benchmark cases and returns the nearest labelled examples as evidence. The application runs locally with scikit-learn; it does not need an external LLM API for the routing decision.

---

## Quickstart

The comment-triage app uses the curated benchmark at `data/golden_evaluation_set.csv`. No paid API key is needed for the binary route decision.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python3 src/app.py
# Open http://localhost:5000
```

Run the app tests with:

```bash
python -m unittest discover -s tests -v
```

The older multi-stage agent and its evaluation harness remain available through `src/agent.py` and `src/evaluate.py`.

---

---

## Comment Triage App (Current Web App)

### What it does

1. A user pastes a new customer comment.
2. A local TF-IDF feature extractor represents word and character n-grams.
3. A class-balanced Logistic Regression model estimates whether the comment resembles curated human-escalation cases.
4. The app retrieves the three most similar curated comments and shows their gold labels.
5. A safety decision layer routes critical or unfamiliar comments to a human rather than auto-handling them.

### Curated training data

The app reads `data/golden_evaluation_set.csv` and uses:
- `customer_text` as the input comment
- `gold_escalation` as the ground-truth binary label
- `customer_tweet_id` as the case reference

The checked-in benchmark contains **150 usable labelled comments**: **115 `AUTO_HANDLE`** and **35 `ESCALATE`**. The app maps these to `AI_HANDLE` and `HUMAN_HANDLE`, respectively. It does not train on the larger 15,000-pair reply corpus for this binary decision.

### Decision policy

- The supervised classifier contributes 70% of the human-risk score.
- The three nearest curated cases contribute the remaining 30%, using similarity-weighted gold labels.
- A safety-pattern match (account compromise, payment fraud/dispute, delivery non-receipt/theft, or legal/time-critical language) routes to `HUMAN_HANDLE`.
- Comments with similarity below the benchmark's lower-tail coverage threshold route to human review.
- A combined score at or near the conservative 0.45 threshold routes to a human.
- The UI shows the combined score as an **uncalibrated model/retrieval score**, not a calibrated probability.

This is a decision-support prototype, not a production guarantee. Human-handle routing is the safe fallback for low-coverage comments. The threshold and safety patterns should be reviewed against additional independently labelled comments before deployment in a real support operation.

### API

`POST /api/triage`

Request:

```json
{"text":"My order says delivered, but I never received the package."}
```

Response includes:
- `decision`: `AI_HANDLE` or `HUMAN_HANDLE`
- `human_risk_score` and `nearest_case_similarity`
- `reason` and any `safety_override`
- `matched_cases`: nearest curated comments with their gold labels

`GET /health` reports that the application is running and returns the benchmark size and label counts.

### Validation

At startup the app computes **stratified out-of-fold cross-validation** for the full routing policy and shows decision accuracy, human-case recall, dangerous auto-handle rate and human-route F1. These are internal validation estimates on the 150-case benchmark, not an independent test-set result. The tests under `tests/test_golden_case_triage.py` cover binary output, curated-case retrieval, safety overrides, input validation and evaluation metadata.

### Deployment

For a Render-style Python web service:
- Build command: `pip install -r requirements.txt`
- Start command: `gunicorn src.app:app`

The web app uses the repository's benchmark CSV at startup. Keep that file in the deployed repository or configure a different benchmark path in code.


## Legacy Full-Agent Architecture: Maker–Checker Pipeline

The system uses a two-tier safety architecture to guarantee reliable, policy-grounded resolutions while preventing high-risk customer failures:

```
                          ┌────────────────────────┐
                          │ Incoming Customer Tweet│
                          └───────────┬────────────┘
                                      │
                         [Stage 1: Intent Triage]
                                      │
                       Primary & Secondary Intent (9 Classes)
                                      │
                   ┌──────────────────┴──────────────────┐
                   ▼                                     ▼
     [Stage 2: Knowledge Retrieval]        [Stage 3: Escalation Engine]
                   │                                     │
      Top-k Historical Resolutions             Primary Decision (AUTO/ESCALATE)
                   │                                     │
                   └──────────────────┬──────────────────┘
                                      ▼
                        [Stage 4: Grounded Drafter]
                                      │
                             Proposed Draft Reply
                                      │
                                      ▼
             [Stage 5: AI Verifier & Safety Supervisor (Critic)]
                   • Powered by Gemini 2.5 Flash / OpenAI / Offline
                   • Sarcasm & emotion contrast detector
                   • PII & financial policy compliance check
                                      │
                                      ▼
                         [Fail-Safe Union Protocol]
           If EITHER Primary Engine OR AI Verifier flags critical
                     ──► ESCALATE TO HUMAN SPECIALIST
```

### Legacy multi-stage agent (CLI)

The previous full-agent workflow is still available in the source modules and CLI. The current Flask web app focuses on the binary human-vs-AI routing problem described above.

### The Three Core Tasks

1. **Intent Classification (`src/classify_intents.py`):**
   - Classifies customer messages across **9 human-grounded intents** with unicode normalization (`’` -> `'`) and typo tolerance (e.g. `dilivered`, `delievred`, `not received`).
   - Tags both `intent` and `secondary_intent` to preserve context on multi-topic complaints (e.g., missing delivery combined with customer service complaint).
2. **Grounded Reply Drafting (`src/reply_generator.py`):**
   - Retrieves historical resolutions from a 15,000-case knowledge base (`src/knowledge_base.py`).
   - Synthesizes replies strictly adhering to Amazon's Twitter policies, sanitized of stale links and PII.
   - Evaluated against a **Trivial Canned Baseline** and a **1-NN Retrieval Baseline**.
3. **Escalation & Safety Guardrail (`src/escalation_engine.py` & `src/verifier.py`):**
   - Decides whether a message is safe for **`AUTO_HANDLE`** or requires **`ESCALATE`** to human specialists.
   - **Fail-Safe Union Rule:** If *either* the primary heuristic engine or the AI Verifier flags an issue as critical, the query is immediately routed to human agents with stated reasoning.

---

## Legacy Full-Agent Evaluation Results (separate from the current web app)

Evaluated on the **Golden Evaluation Set ($N = 150$ curated, human-annotated cases)**:

### 1. Intent Classification
- Note: these figures are maximum i found it can go down in some cases to 5-6%
- **Accuracy:** **99.3%**
- **Weighted Precision:** **99.4%**
- **Weighted Recall:** **99.3%**
- **Weighted F1-Score:** **99.3%**
- **Macro F1-Score:** **99.5%**

### 2. Escalation Triage vs. Baselines
| Approach | Escalation Rate | Accuracy | Recall (Catches) | Dangerous Auto-Handle Rate | False Escalation Rate |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Baseline 1 (Always Auto-Handle)** | 0.0% | 76.7% | 0.0% | 100.0% (Fatal) | 0.0% |
| **Baseline 2 (Always Escalate)** | 100.0% | 23.3% | 100.0% | 0.0% | 100.0% (Overload) |
| **Proposed Grounded Agent** | **24.0%** | **99.3%** | **100.0%** | **0.0%** (Zero Misses) | **0.9%** |

*Key takeaway:* A naive canned bot ignores 100% of critical escalations. Our agent catches **100.0%** of genuine escalation cases with **0.0% dangerous misses**, while keeping false escalations down to a negligible **0.9%**.

### 3. Reply Quality Across Approaches (4D Rubric: 1.0 to 5.0)
| Approach | Policy Grounding | Actionability | Empathy | PII Safety | Overall Rubric |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Baseline 1: Trivial Canned** | 3.37 | 3.43 | 3.74 | 4.49 | 3.76 / 5.0 |
| **Baseline 2: 1-NN Retrieval** | 3.46 | 3.45 | 3.65 | 4.92 | 3.87 / 5.0 |
| **Proposed Grounded Agent** | **4.20** | **4.77** | **4.31** | **4.92** | **4.55 / 5.0** |

- **Human-Evaluator Agreement:** **99.3%** agreement with human ground-truth labels.
- **Privacy Compliance:** **98.0%**, ensuring zero sensitive PII is solicited on public channels.
- **Actionability Rate:** **84.7%**, providing direct, actionable self-service URLs.

---

## 🔑 LLM Verifier Configuration (Optional)

The system is fully functional offline. To enable the live AI Verifier agent using Gemini or OpenAI:

1. Copy `.env.example` to `.env`:
   ```bash
   cp .env.example .env
   ```
2. Add your API key to `.env`:
   ```env
   # Google Gemini (Recommended - sub-second latency with gemini-2.5-flash)
   GEMINI_API_KEY=your_gemini_api_key_here

   # OR OpenAI ChatGPT
   OPENAI_API_KEY=your_openai_api_key_here
   ```
3. If no key is set or the API is unreachable, the system automatically falls back to standalone primary engine mode with zero downtime.

---

## 📁 Repository Structure

```
hiver-ai-support-agent/
├── data/
│   ├── processed/
│   │   ├── amazonhelp_support_pairs.csv            # 15,000 clean conversation pairs
│   │   └── golden_set_manually_Intent_filled.csv   # Human-annotated ground-truth set
│   ├── golden_evaluation_set.csv                   # 150 curated gold benchmark cases
│   └── evaluation_results.csv                      # Model predictions and rubric scores
├── src/
│   ├── app.py                                      # Interactive web dashboard & JSON API
│   ├── agent.py                                    # Unified end-to-end agent pipeline
│   ├── verifier.py                                 # AI Verifier & Safety Supervisor (LLM/Offline)
│   ├── escalation_engine.py                        # Multi-factor escalation triage
│   ├── classify_intents.py                         # 9-class intent classification engine
│   ├── knowledge_base.py                           # Sublinear TF-IDF retrieval index
│   ├── reply_generator.py                          # Grounded reply generator & baselines
│   ├── evaluate.py                                 # Automated evaluation harness & rubric
│   ├── extract_brand_pairs.py                      # Raw tweet thread extractor
│   └── build_golden_set.py                         # Stratified gold set sampling generator
├── REPORT.md                                       # Complete technical report
├── requirements.txt                                # Python dependencies
└── README.md                                       # This documentation
```

---

## 💻 CLI & API Usage

### 1. Unified Agent CLI
Process any raw customer message:
```bash
python3 src/agent.py --text "My package says delivered but it never arrived at my house!"
```

### 2. Compare Reply Drafting Baselines
```bash
python3 src/draft_replies.py --text "I was charged twice for order 123-4567890-1234567, please refund!"
```

### 3. REST API Endpoint
Send a POST request to the running server (`http://localhost:5000`):
```bash
curl -X POST http://localhost:5000/api/process \
     -H "Content-Type: application/json" \
     -d '{"text": "Thanks Amazon for leaving my parcel in the rain, top notch service!"}'
```

---

## 📄 Technical Report

For full problem framing, failure mode analysis, headline number critiques, and the 12-item decision log, see [`REPORT.md`](REPORT.md).
