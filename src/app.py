"""Focused web app for human-vs-AI customer comment triage.

The classifier is trained locally from data/golden_evaluation_set.csv. No LLM
API is called for the binary routing decision.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

from flask import Flask, jsonify, render_template_string, request

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.golden_case_triage import GoldenCaseTriage

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 1024 * 1024

print("Loading curated customer-comment benchmark...")
triage_model = GoldenCaseTriage()
print(
    f"Triage model ready: {len(triage_model.texts)} curated comments "
    f"({triage_model.label_counts[ 'AI_HANDLE' ]} AI-handle, "
    f"{triage_model.label_counts[ 'HUMAN_HANDLE' ]} human-handle)."
)

HTML_TEMPLATE = """
<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>Customer Comment Triage</title>
  <style>
    :root {
      color-scheme: dark;
      --bg: #0b1120; --panel: #111c2e; --panel2: #0d1728;
      --line: #24344d; --text: #e6edf7; --muted: #91a1b8;
      --blue: #60a5fa; --green: #34d399; --red: #fb7185; --amber: #fbbf24;
    }
    * { box-sizing: border-box; }
    body { margin: 0; background: radial-gradient(circle at 10% 0%, #172943 0, var(--bg) 42%);
      color: var(--text); font-family: Inter, ui-sans-serif, system-ui, -apple-system, sans-serif; }
    .wrap { max-width: 1180px; margin: 0 auto; padding: 34px 22px 60px; }
    header { display:flex; justify-content:space-between; align-items:center; gap:20px; margin-bottom:34px; }
    .brand { display:flex; align-items:center; gap:13px; }
    .logo { width:42px; height:42px; border-radius:13px; display:grid; place-items:center;
      background:#1d3555; color:#93c5fd; font-weight:900; font-size:19px; border:1px solid #345276; }
    h1 { font-size:18px; margin:0; letter-spacing:-.02em; }
    .subtitle { color:var(--muted); font-size:12px; margin-top:4px; }
    .status { color:#86efac; background:#0d2a25; border:1px solid #1d5549; padding:8px 12px;
      border-radius:30px; font-size:11px; white-space:nowrap; }
    .hero { max-width:780px; margin-bottom:26px; }
    .eyebrow { text-transform:uppercase; letter-spacing:.14em; font-size:10px; color:var(--blue); font-weight:800; }
    h2 { font-size:34px; letter-spacing:-.045em; margin:9px 0 10px; line-height:1.12; }
    .hero p { color:var(--muted); font-size:14px; line-height:1.7; margin:0; }
    .grid { display:grid; grid-template-columns:minmax(0, .92fr) minmax(0, 1.08fr); gap:18px; align-items:start; }
    .panel { background:rgba(17,28,46,.94); border:1px solid var(--line); border-radius:18px; padding:22px; box-shadow:0 18px 48px rgba(0,0,0,.18); }
    .panel h3 { margin:0 0 7px; font-size:14px; }
    .help { color:var(--muted); font-size:12px; line-height:1.6; margin:0 0 17px; }
    textarea { width:100%; min-height:178px; background:#091323; color:var(--text); border:1px solid #2a3d59;
      border-radius:12px; padding:14px; outline:none; resize:vertical; font:13px/1.65 inherit; }
    textarea:focus { border-color:#60a5fa; box-shadow:0 0 0 3px rgba(96,165,250,.12); }
    .counter { display:flex; justify-content:space-between; color:#71839d; font-size:10px; margin:7px 1px 15px; }
    button { cursor:pointer; }
    .primary { width:100%; border:0; border-radius:11px; padding:13px 16px; color:#07111f; font-weight:800;
      background:linear-gradient(100deg,#93c5fd,#60a5fa); transition:filter .15s, transform .15s; }
    .primary:hover { filter:brightness(1.08); transform:translateY(-1px); }
    .primary:disabled { opacity:.55; cursor:wait; transform:none; }
    .samples { display:flex; flex-wrap:wrap; gap:7px; margin-top:18px; }
    .sample { border:1px solid #2a3b55; background:#0c1728; color:#b7c5d9; border-radius:30px; padding:7px 10px; font-size:10px; }
    .sample:hover { border-color:#649bda; color:#fff; }
    .placeholder { min-height:440px; display:flex; flex-direction:column; align-items:center; justify-content:center;
      text-align:center; color:var(--muted); }
    .placeholder-icon { width:58px; height:58px; display:grid; place-items:center; border-radius:17px; background:#1b2a40; font-size:25px; margin-bottom:15px; }
    .placeholder strong { color:#dce7f7; font-size:14px; }
    .placeholder p { max-width:350px; font-size:12px; line-height:1.7; }
    .hidden { display:none !important; }
    .result-head { display:flex; align-items:center; justify-content:space-between; gap:12px; margin-bottom:16px; }
    .decision { border-radius:13px; padding:15px; border:1px solid var(--line); background:#0a1424; }
    .decision.human { border-color:#7f3046; background:rgba(94,25,47,.22); }
    .decision.ai { border-color:#1d6652; background:rgba(11,75,57,.22); }
    .decision-label { display:flex; align-items:center; gap:10px; font-size:18px; font-weight:900; letter-spacing:-.02em; }
    .decision.human .decision-label { color:#fda4af; }
    .decision.ai .decision-label { color:#6ee7b7; }
    .decision-reason { margin:10px 0 0; color:#c3d0e1; font-size:12px; line-height:1.65; }
    .metrics { display:grid; grid-template-columns:repeat(3,1fr); gap:8px; margin-top:13px; }
    .metric { background:#0b1627; border:1px solid #24344c; padding:12px; border-radius:11px; }
    .metric b { display:block; font-size:19px; color:#e5edf8; }
    .metric span { display:block; font-size:10px; color:var(--muted); margin-top:4px; }
    .section-title { display:flex; justify-content:space-between; gap:10px; align-items:center; margin:22px 0 10px; }
    .section-title h4 { margin:0; font-size:12px; }
    .muted { color:var(--muted); font-size:10px; }
    .matched { display:flex; flex-direction:column; gap:8px; }
    .case { border:1px solid #263750; background:#0b1627; border-radius:11px; padding:12px; }
    .case-head { display:flex; justify-content:space-between; gap:10px; align-items:center; margin-bottom:7px; }
    .case-id { color:#93c5fd; font-size:10px; font-weight:700; }
    .case-label { font-size:9px; border-radius:20px; padding:4px 7px; font-weight:800; }
    .case-label.human { color:#fda4af; background:#482130; }
    .case-label.ai { color:#6ee7b7; background:#12372e; }
    .case-text { color:#c4cfde; font-size:11px; line-height:1.6; margin:0; }
    .case-sim { color:#7f91aa; font-size:9px; margin-top:7px; }
    .notice { margin-top:15px; padding:10px 12px; border-radius:10px; background:#101e31; color:#91a1b8; font-size:10px; line-height:1.6; }
    .benchmark { margin-top:18px; }
    .benchmark-top { display:flex; justify-content:space-between; align-items:center; gap:10px; margin-bottom:12px; }
    .benchmark-top h4 { margin:0; font-size:12px; }
    .benchmark-grid { display:grid; grid-template-columns:repeat(4,1fr); gap:7px; }
    .benchmark-item { background:#0b1627; border:1px solid #24344c; border-radius:10px; padding:10px; }
    .benchmark-item b { display:block; font-size:16px; color:#dce8f8; }
    .benchmark-item span { display:block; color:var(--muted); font-size:9px; margin-top:4px; }
    .benchmark-foot { color:#70829c; font-size:9px; line-height:1.5; margin:10px 0 0; }
    .error { color:#fda4af; font-size:11px; margin-top:10px; }
    footer { color:#697c96; text-align:center; font-size:10px; margin-top:30px; }
    @media(max-width:850px) { .grid { grid-template-columns:1fr; } .placeholder { min-height:240px; } }
    @media(max-width:520px) { .wrap { padding:22px 14px 40px; } header { align-items:flex-start; } .status { white-space:normal; text-align:center; max-width:125px; } h2 { font-size:28px; } .panel { padding:17px; } .benchmark-grid { grid-template-columns:repeat(2,1fr); } .metrics { grid-template-columns:1fr 1fr 1fr; } }
  </style>
</head>
<body>
  <div class="wrap">
    <header>
      <div class="brand">
        <div class="logo">CT</div>
        <div>
          <h1>Customer Comment Triage</h1>
          <div class="subtitle">Human review vs AI handling · Curated-case classifier</div>
        </div>
      </div>
      <div class="status">● Local model ready · No LLM call</div>
    </header>

    <section class="hero">
      <div class="eyebrow">Support operations · decision support</div>
      <h2>Should this comment go to a person or an AI agent?</h2>
      <p>Paste a new customer comment. The classifier compares it with the 150 manually labelled benchmark cases, estimates escalation risk, and shows the closest examples behind its recommendation.</p>
    </section>

    <main class="grid">
      <section class="panel">
        <h3>New customer comment</h3>
        <p class="help">Paste the message exactly as received. The app uses a local model trained on the curated benchmark and does not send comments to an external AI provider.</p>
        <form id="triageForm">
          <textarea id="commentText" maxlength="5000" placeholder="Example: My order shows delivered, but I never received the package. Can someone investigate?" required></textarea>
          <div class="counter"><span>Maximum 5,000 characters</span><span id="charCount">0 / 5,000</span></div>
          <button class="primary" id="submitBtn" type="submit">Classify comment →</button>
          <div id="errorBox" class="error hidden" role="alert"></div>
        </form>
        <div class="section-title"><h4>Try an example</h4><span class="muted">Click to load</span></div>
        <div class="samples">
          <button class="sample" type="button" data-text="My package is marked delivered, but I never received it.">📦 Not received</button>
          <button class="sample" type="button" data-text="Someone has accessed my account and is purchasing gift cards without my permission.">🔐 Account compromised</button>
          <button class="sample" type="button" data-text="How can I check the estimated delivery date for my order?">🚚 Tracking question</button>
          <button class="sample" type="button" data-text="I was charged twice for the same order and need the extra payment returned.">💳 Double charge</button>
          <button class="sample" type="button" data-text="The item I received is a different size from the one I ordered.">📦 Wrong item</button>
          <button class="sample" type="button" data-text="Thank you for resolving my question so quickly.">🙂 Thank you</button>
        </div>
        <div class="notice">Safety behavior: urgent, account-security, payment-dispute, delivery non-receipt and low-similarity comments are routed to a human. Treat this as decision support, not unattended production automation.</div>
      </section>

      <section class="panel">
        <div id="placeholder" class="placeholder">
          <div class="placeholder-icon">⌁</div>
          <strong>Waiting for a comment</strong>
          <p>Submit a customer comment to see the recommended route, model score and the most similar curated examples.</p>
        </div>

        <div id="resultView" class="hidden">
          <div class="result-head">
            <div>
              <div class="eyebrow">Triage result</div>
              <h3 style="font-size:15px;margin:5px 0 0">Recommended handling route</h3>
            </div>
            <span class="muted" id="benchmarkSize"></span>
          </div>
          <div id="decisionCard" class="decision">
            <div class="decision-label"><span id="decisionIcon"></span><span id="decisionText"></span></div>
            <p class="decision-reason" id="decisionReason"></p>
          </div>

          <div class="metrics">
            <div class="metric"><b id="humanScore">—</b><span>Combined human-risk score</span></div>
            <div class="metric"><b id="nearestSimilarity">—</b><span>Nearest-case similarity</span></div>
            <div class="metric"><b id="neighborVote">—</b><span>Human share of top matches</span></div>
          </div>

          <div class="section-title">
            <h4>Closest curated cases</h4>
            <span class="muted">Grounding evidence</span>
          </div>
          <div id="matchedCases" class="matched"></div>
          <div class="notice" id="policyNote"></div>
        </div>
      </section>
    </main>

    <section class="panel benchmark">
      <div class="benchmark-top">
        <div>
          <h4>Benchmark validation</h4>
          <div class="muted" style="margin-top:4px">Out-of-fold evaluation · predictions made by models that did not train on each evaluated row</div>
        </div>
        <span class="muted">{{ benchmark_size }} curated cases</span>
      </div>
      <div class="benchmark-grid">
        <div class="benchmark-item"><b>{{ metrics.accuracy_pct }}</b><span>Decision accuracy</span></div>
        <div class="benchmark-item"><b>{{ metrics.human_recall_pct }}</b><span>Human-case recall</span></div>
        <div class="benchmark-item"><b>{{ metrics.dangerous_miss_pct }}</b><span>Dangerous auto-handle rate</span></div>
        <div class="benchmark-item"><b>{{ metrics.human_f1_pct }}</b><span>Human-route F1</span></div>
      </div>
      <p class="benchmark-foot">{{ metrics.evaluation_method }}. These are internal validation results on the curated dataset, not an independent production test. Threshold and safety rules are product choices and should be re-evaluated as additional human-reviewed cases are collected.</p>
    </section>

    <footer>Customer Comment Triage · TF-IDF + Logistic Regression · Human-reviewed benchmark</footer>
  </div>

  <script>
    const form = document.getElementById('triageForm');
    const textArea = document.getElementById('commentText');
    const submitBtn = document.getElementById('submitBtn');
    const errorBox = document.getElementById('errorBox');
    const charCount = document.getElementById('charCount');

    textArea.addEventListener('input', () => {
      charCount.textContent = textArea.value.length + ' / 5,000';
    });

    document.querySelectorAll('.sample').forEach(button => {
      button.addEventListener('click', () => {
        textArea.value = button.dataset.text || '';
        textArea.dispatchEvent(new Event('input'));
        textArea.focus();
      });
    });

    function addText(parent, tag, className, text) {
      const element = document.createElement(tag);
      if (className) element.className = className;
      element.textContent = text == null ? '' : String(text);
      parent.appendChild(element);
      return element;
    }

    function renderCases(cases) {
      const container = document.getElementById('matchedCases');
      container.replaceChildren();

      cases.forEach(item => {
        const card = document.createElement('article');
        card.className = 'case';
        const head = document.createElement('div');
        head.className = 'case-head';
        addText(head, 'span', 'case-id', 'Curated case ' + item.case_id);
        const isHuman = item.gold_decision === 'HUMAN_HANDLE';
        addText(head, 'span', 'case-label ' + (isHuman ? 'human' : 'ai'), isHuman ? 'HUMAN HANDLE' : 'AI HANDLE');
        card.appendChild(head);
        addText(card, 'p', 'case-text', item.comment);
        addText(card, 'div', 'case-sim', 'Cosine similarity: ' + Number(item.similarity).toFixed(3));
        container.appendChild(card);
      });
    }

    function renderResult(data) {
      document.getElementById('placeholder').classList.add('hidden');
      document.getElementById('resultView').classList.remove('hidden');

      const isHuman = data.decision === 'HUMAN_HANDLE';
      const card = document.getElementById('decisionCard');
      card.className = 'decision ' + (isHuman ? 'human' : 'ai');
      document.getElementById('decisionIcon').textContent = isHuman ? '↗' : '✓';
      document.getElementById('decisionText').textContent = data.decision_label.toUpperCase();
      document.getElementById('decisionReason').textContent = data.reason;
      document.getElementById('benchmarkSize').textContent = data.benchmark_size + ' labelled examples';
      document.getElementById('humanScore').textContent = (data.human_risk_score * 100).toFixed(1) + '%';
      document.getElementById('nearestSimilarity').textContent = Number(data.nearest_case_similarity).toFixed(3);
      document.getElementById('neighborVote').textContent = (data.nearest_cases_human_share * 100).toFixed(1) + '%';
      document.getElementById('policyNote').textContent =
        'Decision policy: ' + data.decision_policy +
        '. The combined model/retrieval score is uncalibrated; it is not a guaranteed probability. ' +
        (data.safety_override ? 'Safety override: ' + data.safety_override : 'No safety override triggered.');
      renderCases(data.matched_cases || []);
    }

    form.addEventListener('submit', async (event) => {
      event.preventDefault();
      const text = textArea.value.trim();
      errorBox.classList.add('hidden');
      if (!text) {
        errorBox.textContent = 'Please enter a customer comment.';
        errorBox.classList.remove('hidden');
        return;
      }

      submitBtn.disabled = true;
      submitBtn.textContent = 'Analyzing curated cases…';

      try {
        const response = await fetch('/api/triage', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ text })
        });
        const payload = await response.json();
        if (!response.ok) throw new Error(payload.error || 'Triage request failed.');
        renderResult(payload);
      } catch (error) {
        errorBox.textContent = error.message || 'Could not classify this comment.';
        errorBox.classList.remove('hidden');
      } finally {
        submitBtn.disabled = false;
        submitBtn.textContent = 'Classify comment →';
      }
    });
  </script>
</body>
</html>
"""


@app.route("/", methods=["GET"])
def index():
    metrics = triage_model.cv_metrics
    return render_template_string(
        HTML_TEMPLATE,
        benchmark_size=len(triage_model.texts),
        metrics={
            "accuracy_pct": f"{metrics['accuracy'] * 100:.1f}%",
            "human_recall_pct": f"{metrics['human_recall'] * 100:.1f}%",
            "dangerous_miss_pct": f"{metrics['dangerous_auto_handle_rate'] * 100:.1f}%",
            "human_f1_pct": f"{metrics['human_f1'] * 100:.1f}%",
            "evaluation_method": metrics["evaluation_method"],
        },
    )


@app.route("/api/triage", methods=["POST"])
def classify_comment():
    payload = request.get_json(silent=True)
    if not isinstance(payload, dict):
        return jsonify({"error": "Request body must be a JSON object."}), 400

    text = payload.get("text")
    if not isinstance(text, str):
        return jsonify({"error": "'text' must be a string."}), 400

    try:
        result = triage_model.classify(text)
        return jsonify(result)
    except ValueError as error:
        return jsonify({"error": str(error)}), 400
    except Exception:
        app.logger.exception("Comment triage failed.")
        return jsonify({"error": "Could not classify this comment. Check the server log."}), 500


@app.route("/health", methods=["GET"])
def health():
    return jsonify(
        {
            "status": "ok",
            "benchmark_cases": len(triage_model.texts),
            "labels": triage_model.label_counts,
            "model": "tfidf-logistic-regression",
        }
    )


@app.errorhandler(413)
def request_too_large(_error):
    return jsonify({"error": "Request is too large."}), 413


if __name__ == "__main__":
    port = int(os.environ.get("PORT", "5000"))
    app.run(host="0.0.0.0", port=port, debug=False)
