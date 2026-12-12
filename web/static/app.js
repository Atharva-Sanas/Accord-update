const PRESETS = [
  {
    label: "Corridor width",
    jurisdiction: "England",
    document: "Approved Document M",
    text: "Corridor width shall not be less than 1.5 metres.",
  },
  {
    label: "Fire doors",
    jurisdiction: "Finland",
    document: "Fire Safety",
    text: "Fire doors should have self-closing mechanisms.",
  },
  {
    label: "Ramp landing",
    jurisdiction: "Finland",
    document: "Accessibility of Buildings",
    text: "There shall be a horizontal landing with a length of at least 1,500 millimetres at the lower and upper end of the ramp.",
  },
];

function addPresets() {
  const box = document.querySelector("#presets");
  PRESETS.forEach((p) => {
    const btn = document.createElement("button");
    btn.type = "button";
    btn.textContent = p.label;
    btn.addEventListener("click", () => {
      document.querySelector("#text").value = p.text;
      document.querySelector("#jurisdiction").value = p.jurisdiction;
      document.querySelector("#document").value = p.document;
      analyze();
    });
    box.appendChild(btn);
  });
}

function renderResult(res) {
  const wrap = document.createElement("div");
  wrap.style.marginBottom = "18px";

  const h = document.createElement("h3");
  h.style.margin = "0 0 6px";
  h.textContent = res.sentence;
  wrap.appendChild(h);

  const badges = document.createElement("div");
  badges.className = "badges";
  const addB = (txt, cls) => {
    const s = document.createElement("span");
    s.className = cls || "badge";
    s.textContent = txt;
    badges.appendChild(s);
  };
  addB(res.filter.passed ? "Filter: Kept" : "Filter: Not Kept", res.filter.passed ? "badge ok" : "badge bad");
  res.filter.groups.forEach((g) => addB(g));
  const sc = res.self_contained.label === "complete-regulatory";
  addB(sc ? "Self-contained" : "Other", sc ? "badge ok" : "badge bad");
  addB(
    `NER Confidence: ${(res.ner_confidence * 100).toFixed(1)}% (${res.ner_tier.category} — ${res.ner_tier.action})`,
    "tier " + res.ner_tier.category
  );
  wrap.appendChild(badges);

  // Highlighted tokens
  const marked = document.createElement("p");
  marked.className = "marked";
  res.tokens.forEach((tok, idx) => {
    const ent = res.entities.find((e) => idx >= e.start && idx < e.end);
    const el = document.createElement(ent ? "mark" : "span");
    if (ent) {
      el.className = "ent " + ent.type;
      el.title = ent.type;
    }
    el.textContent = tok;
    marked.appendChild(el);
    marked.appendChild(document.createTextNode(" "));
  });
  wrap.appendChild(marked);

  // Relations table
  if (res.relations.length) {
    const t = document.createElement("table");
    t.innerHTML =
      "<thead><tr><th>Relation (BERT-RE)</th><th>Entity 1</th><th>Entity 2</th><th>Confidence</th><th>AL Tier</th></tr></thead>";
    const tb = document.createElement("tbody");
    res.relations.forEach((r) => {
      const tr = document.createElement("tr");
      tr.innerHTML = `<td><strong>${r.relation_type}</strong></td>
        <td>${r.head_text} <small>(${r.head_type})</small></td>
        <td>${r.tail_text} <small>(${r.tail_type})</small></td>
        <td>${(r.score * 100).toFixed(1)}%</td>
        <td><span class="tier ${r.confidence_tier.category}">${r.confidence_tier.category}</span></td>`;
      tb.appendChild(tr);
    });
    t.appendChild(tb);
    wrap.appendChild(t);
  } else {
    const p = document.createElement("p");
    p.className = "status";
    p.textContent = "No non-none relation predicted between extracted entity pairs.";
    wrap.appendChild(p);
  }

  // Hybrid Rule Validation table
  const v = res.validation;
  const vh = document.createElement("h4");
  vh.style.margin = "14px 0 4px";
  vh.textContent = `Hybrid Rule Validation (${v.valid_rules}/${v.total_rules} Valid)`;
  wrap.appendChild(vh);

  if (v.rules.length) {
    const vt = document.createElement("table");
    vt.innerHTML =
      "<thead><tr><th>Rule</th><th>Canonical Expression</th><th>Status</th><th>6-Check Details</th></tr></thead>";
    const vtb = document.createElement("tbody");
    v.rules.forEach((rule) => {
      const tr = document.createElement("tr");
      const statusBadge = rule.valid
        ? '<span class="badge ok">VALID</span>'
        : `<span class="badge bad">REJECTED (${rule.failed_checks.join(", ")})</span>`;
      const checksText = Object.entries(rule.checks)
        .map(([k, ok]) => `${ok ? "✓" : "✗"} ${k.replace(/_/g, " ")}`)
        .join(" · ");
      tr.innerHTML = `<td>${rule.rule_id}</td><td><code>${rule.canonical}</code></td><td>${statusBadge}</td><td><small>${checksText}</small></td>`;
      vtb.appendChild(tr);
    });
    vt.appendChild(vtb);
    wrap.appendChild(vt);
  }
  return wrap;
}

async function analyze(evt) {
  if (evt) evt.preventDefault();
  const status = document.querySelector("#status");
  const out = document.querySelector("#output");
  status.textContent = "Running BERT+BiLSTM+CRF, BERT-RE, and Hybrid Rule Validator...";
  try {
    const resp = await fetch("/api/analyze", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        text: document.querySelector("#text").value,
        jurisdiction: document.querySelector("#jurisdiction").value,
        document: document.querySelector("#document").value,
        t_high: parseFloat(document.querySelector("#t-high").value),
        t_low: parseFloat(document.querySelector("#t-low").value),
        show_none: document.querySelector("#show-none").checked,
      }),
    });
    const data = await resp.json();
    if (!resp.ok) throw new Error(data.error || "Analysis failed");
    out.innerHTML = "";
    data.results.forEach((r) => out.appendChild(renderResult(r)));
    status.textContent = "Completed PAL-TF analysis.";
  } catch (err) {
    status.textContent = "Error: " + err.message;
  }
}

async function loadSummary() {
  try {
    const resp = await fetch("/api/summary");
    if (!resp.ok) return;
    const data = await resp.json();
    const prev = data.comparison.previous;
    const cur = data.comparison.new;
    const kpis = [
      ["NER Micro-F1", cur.ner_micro_f1, prev.ner_micro_f1],
      ["NER Macro-F1", cur.ner_macro_f1, prev.ner_macro_f1],
      ["RE Accuracy", cur.re_accuracy, prev.re_accuracy],
      ["RE Macro-F1", cur.re_macro_f1, prev.re_macro_f1],
      ["RE Weighted-F1", cur.re_weighted_f1, prev.re_weighted_f1],
      ["Rule Validation Pass", data.rule_validation.pass_rate, null],
    ];
    const grid = document.querySelector("#kpi-grid");
    grid.innerHTML = "";
    kpis.forEach(([label, nv, ov]) => {
      const card = document.createElement("article");
      card.className = "card kpi";
      let deltaHtml = "";
      if (ov !== null) {
        const d = nv - ov;
        const sign = d >= 0 ? "+" : "";
        deltaHtml = `<div class="delta ${d < 0 ? "neg" : ""}">${sign}${d.toFixed(3)} vs Previous (${ov.toFixed(3)})</div>`;
      } else {
        deltaHtml = `<div class="delta">${data.rule_validation.valid_rules}/${data.rule_validation.total_rules} rules passed all 6 checks</div>`;
      }
      card.innerHTML = `<strong>${(nv).toFixed(3)}</strong>${deltaHtml}<span>${label}</span>`;
      grid.appendChild(card);
    });

    const addFigs = (selector, list) => {
      const el = document.querySelector(selector);
      el.innerHTML = "";
      list.forEach(([file, cap]) => {
        const f = document.createElement("figure");
        f.innerHTML = `<img src="/figures/${file}" alt="${cap}"><figcaption>${cap}</figcaption>`;
        el.appendChild(f);
      });
    };
    addFigs("#comparison-figs", [
      ["overall_benchmark_bar.png", "Overall Benchmark Comparison: Previous SafeBuild (LR/TF-IDF) vs SafeBuild New (PAL-TF BERT)."],
      ["ner_comparison_bar.png", "Per-category Entity Recognition F1 comparison on the official test split."],
      ["re_comparison_bar.png", "Per-category Relation Classification F1 comparison across baselines, Previous, and New."],
      ["ci_comparison.png", "95% Bootstrap Confidence Intervals: Previous SafeBuild vs SafeBuild New."],
    ]);
    addFigs("#al-figs", [
      ["active_learning_curve.png", "PAL-TF Active Learning progression across iterative expert-verified rounds."],
      ["confidence_distribution.png", "Confidence-aware active learning bucket shifts (High >=85%, Medium 60-84%, Low <60%)."],
      ["rule_validation_summary.png", "Improvement 4: Hybrid Rule-Based Constraint Validation pass rates across all 6 checks."],
      ["re_confusion_new.png", "SafeBuild New (BERT Entity-Marker + Focal Loss) Relation Confusion Matrix."],
    ]);

    const hypBox = document.querySelector("#hyp-table");
    const t = document.createElement("table");
    t.innerHTML =
      "<thead><tr><th>ID</th><th>Hypothesis</th><th>Test</th><th>Delta (New - Prev)</th><th>p-value</th><th>Decision (alpha=0.05)</th></tr></thead>";
    const tb = document.createElement("tbody");
    data.hypotheses.forEach((h) => {
      const p = h.p === 0 ? "< 0.001" : h.p < 0.001 ? h.p.toExponential(2) : h.p.toFixed(4);
      const tr = document.createElement("tr");
      tr.innerHTML = `<td><strong>${h.id}</strong></td><td>${h.name}</td><td>${h.test}</td>
        <td>${h.delta >= 0 ? "+" : ""}${h.delta.toFixed(3)}</td><td>${p}</td>
        <td><span class="badge ${h.reject ? "ok" : ""}">${h.reject ? "Reject H0 (Significant)" : "Fail to Reject H0"}</span></td>`;
      tb.appendChild(tr);
    });
    t.appendChild(tb);
    hypBox.innerHTML = "";
    hypBox.appendChild(t);
  } catch (e) {
    console.error(e);
  }
}

addPresets();
document.querySelector("#analyze-form").addEventListener("submit", analyze);
loadSummary();
analyze();
