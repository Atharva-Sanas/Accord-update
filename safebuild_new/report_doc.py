"""Generate the comprehensive SafeBuild New (PAL-TF) vs Previous SafeBuild Word report."""

from __future__ import annotations

from pathlib import Path

from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.shared import Inches, Pt, RGBColor


def _fmt(v, d=3) -> str:
    return f"{v:.{d}f}" if isinstance(v, float) else str(v)


def _delta(new_v: float, old_v: float) -> str:
    diff = new_v - old_v
    sign = "+" if diff >= 0 else ""
    return f"{sign}{diff:.3f}"


def _p_str(p: float) -> str:
    if p == 0:
        return "< 0.001"
    if p < 0.001:
        return f"{p:.3e}"
    return f"{p:.4f}"


def _table(doc: Document, headers: list[str], rows: list[list]) -> None:
    t = doc.add_table(rows=1 + len(rows), cols=len(headers))
    t.style = "Table Grid"
    for i, h in enumerate(headers):
        cell = t.rows[0].cells[i]
        cell.text = h
        for para in cell.paragraphs:
            for run in para.runs:
                run.bold = True
    for r, row in enumerate(rows):
        for c, val in enumerate(row):
            t.rows[r + 1].cells[c].text = "" if val is None else str(val)
    doc.add_paragraph()


def _fig(doc: Document, path: Path, caption: str) -> None:
    if not path.exists():
        doc.add_paragraph(f"[Figure not found: {path.name}]")
        return
    doc.add_picture(str(path), width=Inches(6.3))
    doc.paragraphs[-1].alignment = WD_ALIGN_PARAGRAPH.CENTER
    p = doc.add_paragraph(caption)
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.runs[0].italic = True
    p.runs[0].font.size = Pt(10)


def _formula(doc: Document, label: str, eq: str, explanation: str) -> None:
    p = doc.add_paragraph()
    r1 = p.add_run(f"{label}: ")
    r1.bold = True
    r2 = p.add_run(eq)
    r2.font.name = "Cambria Math"
    r2.font.size = Pt(11)
    p2 = doc.add_paragraph(explanation)
    p2.paragraph_format.left_indent = Inches(0.25)


def build_comparison_report(
    previous: dict,
    new: dict,
    fig_dir: Path,
    out_path: Path,
) -> Path:
    doc = Document()
    normal = doc.styles["Normal"]
    normal.font.name = "Calibri"
    normal.font.size = Pt(11)
    normal.font.color.rgb = RGBColor(0x14, 0x20, 0x2B)

    # Title block
    h = doc.add_heading("SafeBuild New (PAL-TF)", level=0)
    h.alignment = WD_ALIGN_PARAGRAPH.CENTER
    sub = doc.add_paragraph(
        "Comparative Research Report: Progressive Active Learning with Transformer Fine-Tuning "
        "and Hybrid Rule Validation on the CODE-ACCORD Building Regulatory Corpus"
    )
    sub.alignment = WD_ALIGN_PARAGRAPH.CENTER
    meta = doc.add_paragraph(
        f"Benchmark Corpus: CODE-ACCORD (Hettiarachchi et al., Scientific Data, 2025, DOI {new['paper_doi']})\n"
        f"Pretrained Backbone: {new['backbone']} | Comparison Baseline: Previous SafeBuild Standards (LR + TF-IDF)"
    )
    meta.alignment = WD_ALIGN_PARAGRAPH.CENTER

    prev_ner = previous["ner"]["model"]
    prev_rel = previous["relation"]["model"]
    new_ner = new["ner"]["model"]
    new_rel = new["relation"]["model"]
    cmp_prev = new["comparison"]["previous"]
    cmp_new = new["comparison"]["new"]

    # 1. Findings (Research Gap)
    doc.add_heading("1. Findings and Research Gap", level=1)
    doc.add_paragraph(
        "The CODE-ACCORD corpus (862 self-contained regulatory sentences from England and Finland, "
        "4,297 annotated entities across four categories, and 4,329 annotated relations across ten "
        "categories) provides a high-quality ground truth for Automated Compliance Checking (ACC). "
        "However, our previous baseline implementation (SafeBuild Standards v1, using hand-crafted "
        "token features with Logistic Regression for NER and TF-IDF with Logistic Regression for "
        "Relation Classification) exposed four critical research gaps:"
    )
    gaps = [
        (
            "Gap 1 — Shallow Contextual Modelling in Entity Recognition: "
            f"The previous Logistic Regression tagger achieved an exact-span micro-F1 of {_fmt(prev_ner['micro']['f1'])} "
            f"and struggled especially on multi-word quality spans (F1 = {_fmt(prev_ner['per_type']['quality']['f1'])}). "
            "Independent per-token classification cannot capture long-range regulatory syntax or enforce "
            "global IOB sequence consistency."
        ),
        (
            "Gap 2 — Lexical Bottleneck and Class Imbalance in Relation Classification: "
            f"TF-IDF bags-of-ngrams achieved macro-F1 = {_fmt(prev_rel['macro']['f1'])} and accuracy = "
            f"{_fmt(prev_rel['accuracy'])}. Because TF-IDF counts surface tokens without semantic "
            "alignment between entities, it confuses directional comparisons and suffers severely on "
            "rare relations (less, not-part-of, greater, equal)."
        ),
        (
            "Gap 3 — Static Single-Pass Training Without Uncertainty Awareness: "
            "Building codes are expensive to annotate (CODE-ACCORD required 12 domain annotators across "
            "7 rounds, yielding mean inter-annotator agreement of 0.37). Training once on a static split "
            "ignores model uncertainty and fails to prioritize ambiguous or rare regulatory clauses for "
            "expert verification."
        ),
        (
            "Gap 4 — Absence of Symbolic Rule Validation: "
            "Machine-learning predictions alone can emit syntactically broken rules—such as comparison "
            "operators without numerical values, missing measurement units, incompatible entity types, "
            "or mutually contradictory bounds—which cannot be safely executed in an ACC engine."
        ),
    ]
    for g in gaps:
        doc.add_paragraph(g, style="List Bullet")

    # 2. Objectives
    doc.add_heading("2. Research Objectives", level=1)
    objectives = [
        "Objective 1: Replace manual-feature Logistic Regression NER with a contextual BERT + BiLSTM + Linear-Chain CRF sequence tagger (Improvement 1) to improve multi-word entity boundary detection.",
        "Objective 2: Replace TF-IDF relation classification with a BERT Entity-Marker Transformer ([E1], [/E1], [E2], [/E2]) trained with Class-Weighted Focal Loss (Improvement 2) to improve semantic relation extraction and rare-class recall.",
        "Objective 3: Design and evaluate Confidence-Aware Active Learning (PAL-TF, Improvement 3) using explicit confidence thresholds (High >= 85%, Medium 60-84%, Low < 60%) and uncertainty + rare-class sampling on the official CODE-ACCORD training data while keeping the official test split untouched.",
        "Objective 4: Integrate a Hybrid Rule-Based Constraint Validation layer (Improvement 4) enforcing six symbolic checks (argument existence, type compatibility, numerical units, comparison operands, contradiction freedom, and source traceability).",
        "Objective 5: Conduct rigorous statistical benchmarking (tables, bar/line graphs, 95% bootstrap intervals, McNemar's test, and paired bootstrap hypothesis tests) comparing SafeBuild New (PAL-TF) against Previous SafeBuild Standards and non-neural baselines, and deploy the upgraded 'SafeBuild New' web system.",
    ]
    for obj in objectives:
        doc.add_paragraph(obj, style="List Bullet")

    # 3. Proposed Methodology
    doc.add_heading("3. Proposed Methodology", level=1)
    doc.add_paragraph(
        "SafeBuild New preserves the exact CODE-ACCORD preparation pipeline (document cleaning, NLTK "
        "sentence splitting and tokenization, quantitative/subjective/deontic requirement filtering, "
        "and self-contained sentence classification) and uses the exact official 80/20 stratified "
        "train/test splits (689/173 entity sentences; 3,463/866 relation pairs). No test example is "
        "ever exposed during training, validation, or active-learning selection."
    )
    doc.add_paragraph(
        "To unify all four improvements into one reproducible workflow, the official training split is "
        "partitioned into an initial labelled seed set (45%), an unlabelled pool U (40%), and a "
        "held-out validation set (15%). Both neural models use a pretrained BERT backbone "
        f"({new['backbone']}) fine-tuned end-to-end with AdamW and gradient clipping. Across "
        f"{len(new['ner']['active_learning']) - 1} active-learning iterations, the system scores "
        "pool U, categorizes predictions into High (>=0.85), Medium (0.60-0.84), and Low (<0.60) "
        "confidence tiers, selects the K most uncertain and rare-class-relevant samples for expert "
        "verification (simulated via the CODE-ACCORD gold oracle), adds them to the training set, "
        "and fine-tunes both models. Finally, extracted entity-relation graphs pass through the "
        "six-check Hybrid Rule Validator to emit verified, source-traceable regulatory rules."
    )
    _table(
        doc,
        ["Component", "Previous SafeBuild Standards (v1)", "SafeBuild New (PAL-TF v2)"],
        [
            ["Entity Recognition (NER)", "Manual token features + Logistic Regression", "Pretrained BERT + BiLSTM + Linear-Chain CRF"],
            ["Relation Classification (RE)", "TF-IDF (1-2 grams) + Logistic Regression", "Pretrained BERT + [E1]/[E2] Entity Markers + Focal Loss"],
            ["Imbalance Handling", "Balanced class weights in LR", "Smoothed inverse-frequency Class-Weighted Focal Loss (gamma=2.0)"],
            ["Training Paradigm", "Single-pass static supervised fit", "Confidence-Aware Active Learning (PAL-TF: T_high=0.85, T_low=0.60)"],
            ["Rule Output & Validation", "Direct graph export (no symbolic validation)", "Hybrid ML + 6-Check Symbolic Rule Constraint Validator"],
            ["Web Application", "Static browser weights (SafeBuild Standards)", "Live PyTorch Transformer Backend + Comparison UI (SafeBuild New)"],
        ],
    )

    # 4. Algorithm (PAL-TF)
    doc.add_heading("4. Proposed Algorithm: PAL-TF", level=1)
    doc.add_paragraph(
        "Algorithm PAL-TF (Progressive Active Learning with Transformer Fine-Tuning and Hybrid Validation) "
        "combines Improvements 1, 2, and 3 into the core iterative learning loop and applies Improvement 4 "
        "as the final rule-assurance stage:"
    )
    algo_lines = [
        "Input: Annotated dataset D, Unlabelled pool U, Pretrained BERT model M, T_high = 0.85, T_low = 0.60, batch size K.",
        "Output: Improved BERT+BiLSTM+CRF NER model, Improved BERT Entity-Marker RE model, Validated Regulatory Rules.",
        "1. Split D into Seed Training (T), Validation (V), and untouched Test (E); hold remaining training examples in U.",
        "2. Initialize BERT + BiLSTM + CRF Entity Recognition model from M.",
        "3. Initialize BERT Entity-Marker Relation Classification model from M (with [E1], [/E1], [E2], [/E2] tokens).",
        "4. Train both models on Seed Training set T (CRF NLL loss for NER; Class-Weighted Focal Loss for RE).",
        "5. Evaluate both models on Validation set V.",
        "6. Repeat for r = 1 .. R (until stopping condition is satisfied):",
        "7.     Predict entities and relations for all unlabelled examples in U.",
        "8.     Compute sequence/class confidence c(x) and normalized predictive entropy H(y|x).",
        "9.     Partition U into High (c >= 0.85), Medium (0.60 <= c < 0.85), and Low (c < 0.60) confidence tiers.",
        "10.    Score acquisition priority A(x) = 0.5*(1 - c(x)) + 0.5*H(y|x) + rare_class_bonus + low_conf_bonus.",
        "11.    Select top-K uncertain / rare-class samples from U.",
        "12.    Send selected K samples for expert annotation and verification.",
        "13.    Add verified annotations to Training set T and remove them from U.",
        "14.    Fine-tune both BERT models on updated T and re-evaluate on Validation set V.",
        "15. Predict entities and relations on target/test regulatory sentences using the final models.",
        "16. Construct entity-relation graphs and apply the 6-check Hybrid Rule-Based Constraint Validator.",
        "17. Store validated rules with canonical expressions and source sentence references.",
        "18. Evaluate final models on the untouched CODE-ACCORD Test split E and return models + validated rules.",
    ]
    for line in algo_lines:
        p = doc.add_paragraph(line)
        p.paragraph_format.space_after = Pt(2)
        p.runs[0].font.name = "Consolas"
        p.runs[0].font.size = Pt(9.5)

    doc.add_heading("4.1 Confidence-Aware Active Learning Thresholds", level=2)
    _table(
        doc,
        ["Confidence Tier", "Threshold Range", "Recommended Human-in-the-Loop Action"],
        [
            ["High", "85% - 100% (c >= 0.85)", "Candidate for review and assisted acceptance"],
            ["Medium", "60% - 84% (0.60 <= c < 0.85)", "Expert verification"],
            ["Low", "Below 60% (c < 0.60)", "Priority for expert annotation (combined with rare-class boost)"],
        ],
    )

    # 5. Mathematical Model with Formulas
    doc.add_heading("5. Mathematical Model and Formulations", level=1)
    _formula(
        doc,
        "Eq. (1) BERT Scaled Dot-Product Self-Attention",
        "Attention(Q, K, V) = softmax((Q * K^T) / sqrt(d_k)) * V",
        "where Q, K, V are linear projections of token embeddings and d_k is the head dimension, allowing every regulatory token to attend to full sentence context.",
    )
    _formula(
        doc,
        "Eq. (2) BiLSTM Contextual Sequence Encoding",
        "h_t = [LSTM_fwd(e_t, h_{t-1}); LSTM_bwd(e_t, h_{t+1})],   P_t = W_emit * h_t + b_emit",
        "where e_t is the first-subword BERT representation of word t, and P_t in R^{|Y|} is the emission score vector over the 9 IOB tags.",
    )
    _formula(
        doc,
        "Eq. (3) Linear-Chain CRF Sequence Score and Negative Log-Likelihood",
        "s(x, y) = A_{start, y_1} + sum_{t=1}^{L} P_{t, y_t} + sum_{t=1}^{L-1} A_{y_t, y_{t+1}} + A_{y_L, end}",
        "and L_CRF(x, y) = log Z(x) - s(x, y), where Z(x) = sum_{y'} exp(s(x, y')) is computed exactly via the Forward algorithm, and optimal tags y* = argmax_{y'} s(x, y') are obtained by Viterbi decoding.",
    )
    _formula(
        doc,
        "Eq. (4) CRF Length-Normalized Sequence Confidence",
        "c_NER(x) = exp((s(x, y*) - log Z(x)) / L)  in (0, 1]",
        "Normalizing log-probability by sentence length L prevents long regulatory sentences from being systematically penalized relative to short ones.",
    )
    _formula(
        doc,
        "Eq. (5) BERT Entity-Marker Relation Representation",
        "z(x) = LayerNorm([ h_[CLS] ; h_[E1] ; h_[E2] ])  in R^{3H},   p(r | x) = softmax(W_rel * z(x) + b_rel)",
        "Concatenating the global sentence representation h_[CLS] with the contextualized entity-start marker vectors h_[E1] and h_[E2] directly encodes the directed semantic relation between entity pairs.",
    )
    _formula(
        doc,
        "Eq. (6) Class-Weighted Focal Loss (Improvement 2)",
        "L_Focal(p_t) = -alpha_t * (1 - p_t)^gamma * log(p_t),   alpha_c = min(sqrt(N / (C * N_c)), 6.0)",
        "with focusing parameter gamma = 2.0. Down-weights easy majority-class examples while boosting rare relation classes (less, not-part-of, greater, equal).",
    )
    _formula(
        doc,
        "Eq. (7) Confidence-Aware Uncertainty Acquisition Function (Improvement 3)",
        "A(x) = 0.5 * (1 - c(x)) + 0.5 * H_norm(y | x) + beta_rare * I(y_hat in R_rare) + beta_low * I(c(x) < T_low)",
        "where H_norm(y | x) = -sum_k p_k log(p_k) / log(|Y|) is normalized predictive entropy, beta_rare = 0.25, and beta_low = 0.20.",
    )
    _formula(
        doc,
        "Eq. (8) Hybrid Rule Validation Indicator (Improvement 4)",
        "Valid(r) = C_exist(r) AND C_type(r) AND C_unit(r) AND C_comp(r) AND C_contra(r, R) AND C_trace(r, s)",
        "A machine-generated rule r is accepted into the verified compliance store if and only if all six symbolic constraints evaluate to True.",
    )
    _formula(
        doc,
        "Eq. (9) Evaluation Metrics and McNemar Statistic",
        "F1 = (2 * P * R) / (P + R),   chi^2_McNemar = (|n_10 - n_01| - 1)^2 / (n_10 + n_01)",
        "where n_10 is the count of test items predicted correctly by SafeBuild New and incorrectly by Previous SafeBuild, and n_01 is the reverse.",
    )

    # 6. Evaluation Parameters & Comparison with Scores
    doc.add_heading("6. Evaluation Parameters and Score Comparison", level=1)
    doc.add_paragraph(
        "Both implementations are evaluated on the exact same untouched CODE-ACCORD official test splits "
        "(173 entity sentences with 780 gold spans; 866 relation pairs across 10 classes). Evaluation "
        "parameters include exact-match span Precision, Recall, Micro-F1, and Macro-F1 for NER; "
        "Accuracy, Per-Class F1, Macro-F1, and Support-Weighted F1 for Relation Classification; "
        "95% bootstrap confidence intervals (1,000 resamples); and 6-check pass rates for Hybrid Rule Validation."
    )
    _table(
        doc,
        ["Evaluation Metric", "Previous SafeBuild (LR / TF-IDF)", "SafeBuild New (PAL-TF BERT)", "Change (New - Prev)"],
        [
            ["NER Exact-Span Micro-F1", _fmt(cmp_prev["ner_micro_f1"]), _fmt(cmp_new["ner_micro_f1"]), _delta(cmp_new["ner_micro_f1"], cmp_prev["ner_micro_f1"])],
            ["NER Exact-Span Macro-F1", _fmt(cmp_prev["ner_macro_f1"]), _fmt(cmp_new["ner_macro_f1"]), _delta(cmp_new["ner_macro_f1"], cmp_prev["ner_macro_f1"])],
            ["NER Token Accuracy", _fmt(cmp_prev["ner_token_acc"]), _fmt(cmp_new["ner_token_acc"]), _delta(cmp_new["ner_token_acc"], cmp_prev["ner_token_acc"])],
            ["Relation Accuracy", _fmt(cmp_prev["re_accuracy"]), _fmt(cmp_new["re_accuracy"]), _delta(cmp_new["re_accuracy"], cmp_prev["re_accuracy"])],
            ["Relation Macro-F1", _fmt(cmp_prev["re_macro_f1"]), _fmt(cmp_new["re_macro_f1"]), _delta(cmp_new["re_macro_f1"], cmp_prev["re_macro_f1"])],
            ["Relation Weighted-F1", _fmt(cmp_prev["re_weighted_f1"]), _fmt(cmp_new["re_weighted_f1"]), _delta(cmp_new["re_weighted_f1"], cmp_prev["re_weighted_f1"])],
        ],
    )

    # 7. Performance Comparison in Tabular and Graphical Form
    doc.add_heading("7. Performance Comparison (Tabular and Graphical)", level=1)
    doc.add_heading("7.1 Per-Category Entity Recognition Comparison", level=2)
    ner_rows = []
    for cat in ("object", "property", "quality", "value"):
        old_f1 = prev_ner["per_type"][cat]["f1"]
        new_p = new_ner["per_type"].get(cat, {}).get("precision", 0.0)
        new_r = new_ner["per_type"].get(cat, {}).get("recall", 0.0)
        new_f1 = new_ner["per_type"].get(cat, {}).get("f1", 0.0)
        sup = new_ner["per_type"].get(cat, {}).get("support", 0)
        ner_rows.append([cat, _fmt(old_f1), _fmt(new_p), _fmt(new_r), _fmt(new_f1), _delta(new_f1, old_f1), sup])
    _table(doc, ["Entity Category", "Prev LR F1", "New Precision", "New Recall", "New BERT+CRF F1", "Delta F1", "Support"], ner_rows)
    _fig(doc, fig_dir / "ner_comparison_bar.png", "Figure 1. Per-category Entity Recognition F1: Gazetteer vs Previous LR vs SafeBuild New (BERT+BiLSTM+CRF).")
    _fig(doc, fig_dir / "ner_confusion_new.png", "Figure 2. Entity-type confusion matrix for SafeBuild New (BERT+BiLSTM+CRF) on the official test split.")

    doc.add_heading("7.2 Per-Category Relation Classification Comparison", level=2)
    re_rows = []
    for rel in prev_rel["per_class"]:
        old_f1 = prev_rel["per_class"][rel]["f1"]
        new_p = new_rel["per_class"][rel]["precision"]
        new_r = new_rel["per_class"][rel]["recall"]
        new_f1 = new_rel["per_class"][rel]["f1"]
        sup = new_rel["per_class"][rel]["support"]
        re_rows.append([rel, _fmt(old_f1), _fmt(new_p), _fmt(new_r), _fmt(new_f1), _delta(new_f1, old_f1), sup])
    _table(doc, ["Relation Class", "Prev TF-IDF F1", "New Precision", "New Recall", "New BERT-RE F1", "Delta F1", "Support"], re_rows)
    _fig(doc, fig_dir / "re_comparison_bar.png", "Figure 3. Per-category Relation Classification F1 across Baselines, Previous TF-IDF+LR, and SafeBuild New (BERT-RE+Focal).")
    _fig(doc, fig_dir / "re_confusion_new.png", "Figure 4. Relation confusion matrix for SafeBuild New (BERT Entity-Marker + Focal Loss) on the official test split.")

    # 8. Benchmark Comparison (Tables, Bar & Line Graphs)
    doc.add_heading("8. Benchmark Comparison and Active Learning Dynamics", level=1)
    _table(
        doc,
        ["System / Benchmark", "NER Micro-F1", "NER Macro-F1", "RE Accuracy", "RE Macro-F1", "RE Weighted-F1"],
        [
            ["Gazetteer / Majority Baselines", _fmt(previous["ner"]["gazetteer"]["micro"]["f1"]), _fmt(previous["ner"]["gazetteer"]["macro"]["f1"]), _fmt(previous["relation"]["majority"]["accuracy"]), _fmt(previous["relation"]["majority"]["macro"]["f1"]), _fmt(previous["relation"]["majority"]["weighted"]["f1"])],
            ["Keyword Relation Baseline", "-", "-", _fmt(previous["relation"]["keyword"]["accuracy"]), _fmt(previous["relation"]["keyword"]["macro"]["f1"]), _fmt(previous["relation"]["keyword"]["weighted"]["f1"])],
            ["Previous SafeBuild Standards (LR + TF-IDF)", _fmt(cmp_prev["ner_micro_f1"]), _fmt(cmp_prev["ner_macro_f1"]), _fmt(cmp_prev["re_accuracy"]), _fmt(cmp_prev["re_macro_f1"]), _fmt(cmp_prev["re_weighted_f1"])],
            ["SafeBuild New (PAL-TF: BERT+CRF & BERT-RE)", _fmt(cmp_new["ner_micro_f1"]), _fmt(cmp_new["ner_macro_f1"]), _fmt(cmp_new["re_accuracy"]), _fmt(cmp_new["re_macro_f1"]), _fmt(cmp_new["re_weighted_f1"])],
        ],
    )
    _fig(doc, fig_dir / "overall_benchmark_bar.png", "Figure 5. Overall benchmark bar comparison: Previous SafeBuild Standards vs SafeBuild New (PAL-TF).")
    _fig(doc, fig_dir / "ci_comparison.png", "Figure 6. 95% Bootstrap Confidence Intervals comparing Previous SafeBuild Standards and SafeBuild New.")

    doc.add_heading("8.1 PAL-TF Active Learning Progression (Line Graph & Confidence Distribution)", level=2)
    al_rows = []
    for rn, rr in zip(new["ner"]["active_learning"], new["relation"]["active_learning"]):
        al_rows.append([
            f"Round {rn['round']}",
            rn["train_size"],
            _fmt(rn["val_f1"]),
            _fmt(rn["test_f1"]),
            rr["train_size"],
            _fmt(rr["val_f1"]),
            _fmt(rr["test_f1"]),
        ])
    _table(
        doc,
        ["PAL-TF Round", "NER Train Size", "NER Val Micro-F1", "NER Test Micro-F1", "RE Train Size", "RE Val Macro-F1", "RE Test Macro-F1"],
        al_rows,
    )
    _fig(doc, fig_dir / "active_learning_curve.png", "Figure 7. PAL-TF Active Learning progression (line graph) across iterative expert-verified rounds.")
    _fig(doc, fig_dir / "confidence_distribution.png", "Figure 8. Evolution of High (>=85%), Medium (60-84%), and Low (<60%) confidence tiers in pool U.")

    # 9. System Validation
    doc.add_heading("9. System Validation and Hybrid Rule Constraint Checks", level=1)
    rv = new["rule_validation"]
    doc.add_paragraph(
        f"Improvement 4 (Hybrid Rule-Based Constraint Validation) was executed end-to-end on held-out "
        f"test sentences. Across {rv['total_rules_checked']} extracted candidate rules, "
        f"{rv['valid_rules']} passed all six symbolic checks ({_fmt(rv['pass_rate'] * 100, 1)}% pass rate) "
        f"and {rv['rejected_rules']} were flagged/rejected before entering the verified rule store."
    )
    _table(
        doc,
        ["Symbolic Constraint Check", "Pass Rate (%)"],
        [[k.replace("_", " ").title(), _fmt(v * 100, 1) + "%"] for k, v in rv["check_pass_rates"].items()],
    )
    _fig(doc, fig_dir / "rule_validation_summary.png", "Figure 9. Pass rates across the six Hybrid Rule-Based Constraint Validation checks.")

    sample = rv.get("sample_validated")
    if sample:
        doc.add_paragraph("Held-out end-to-end validated example sentence: " + sample["sentence"])
        s_rows = []
        for rec in sample["validation"]["rules"][:6]:
            s_rows.append([
                rec["rule_id"],
                rec["canonical"],
                _fmt(rec["confidence"]),
                "VALID" if rec["valid"] else "REJECTED (" + ", ".join(rec["failed_checks"]) + ")",
            ])
        if s_rows:
            _table(doc, ["Rule ID", "Canonical Rule", "Confidence", "Validation Status"], s_rows)

    # 10. Hypothesis Testing
    doc.add_heading("10. Hypothesis Testing (SafeBuild New vs Previous SafeBuild)", level=1)
    doc.add_paragraph(
        "Five paired statistical hypothesis tests were executed on the untouched official CODE-ACCORD "
        "test splits at significance level alpha = 0.05 (Bonferroni-adjusted threshold = 0.01)."
    )
    h_rows = []
    for hyp in new["hypotheses"]:
        h_rows.append([
            hyp["id"],
            hyp["name"],
            hyp["test"],
            _fmt(hyp["delta"]),
            _p_str(hyp["p"]),
            "Reject H0 (Significant)" if hyp["reject"] else "Fail to Reject H0",
        ])
    _table(doc, ["ID", "Hypothesis", "Statistical Test", "Delta (New - Prev)", "p-value", "Decision (alpha=0.05)"], h_rows)

    # 11. Result Discussion & Final Conclusion
    doc.add_heading("11. Result Discussion and Final Conclusion", level=1)
    doc.add_paragraph(
        f"Replacing manual-feature Logistic Regression with BERT+BiLSTM+CRF (Improvement 1) changed "
        f"exact-span NER micro-F1 from {_fmt(cmp_prev['ner_micro_f1'])} to {_fmt(cmp_new['ner_micro_f1'])} "
        f"({_delta(cmp_new['ner_micro_f1'], cmp_prev['ner_micro_f1'])}) and macro-F1 from "
        f"{_fmt(cmp_prev['ner_macro_f1'])} to {_fmt(cmp_new['ner_macro_f1'])} "
        f"({_delta(cmp_new['ner_macro_f1'], cmp_prev['ner_macro_f1'])}). "
        f"Replacing TF-IDF with BERT Entity-Marker Relation Classification and Class-Weighted Focal Loss "
        f"(Improvement 2) changed relation accuracy from {_fmt(cmp_prev['re_accuracy'])} to "
        f"{_fmt(cmp_new['re_accuracy'])} ({_delta(cmp_new['re_accuracy'], cmp_prev['re_accuracy'])}), "
        f"macro-F1 from {_fmt(cmp_prev['re_macro_f1'])} to {_fmt(cmp_new['re_macro_f1'])} "
        f"({_delta(cmp_new['re_macro_f1'], cmp_prev['re_macro_f1'])}), and weighted-F1 from "
        f"{_fmt(cmp_prev['re_weighted_f1'])} to {_fmt(cmp_new['re_weighted_f1'])} "
        f"({_delta(cmp_new['re_weighted_f1'], cmp_prev['re_weighted_f1'])})."
    )
    doc.add_paragraph(
        "The PAL-TF active learning curve demonstrates how prioritizing low-confidence (<60%) and "
        "rare-class regulatory clauses steadily improves validation and test performance without "
        "requiring exhaustive upfront annotation of every sentence. Crucially, Improvement 4 (Hybrid "
        "Rule-Based Constraint Validation) catches malformed entity-type pairings, unitless numbers, "
        "and invalid comparison operands before any rule is committed to the compliance store, "
        "bridging the gap between probabilistic NLP extraction and dependable Automated Compliance Checking."
    )
    doc.add_paragraph(
        "Reference: Hettiarachchi, H., Dridi, A., Gaber, M. M., et al. (2025). CODE-ACCORD: A corpus "
        "of building regulatory data for rule generation towards automatic compliance checking. "
        "Scientific Data, 12, 170. https://doi.org/10.1038/s41597-024-04320-x"
    )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    doc.save(out_path)
    return out_path
