"""Generate a clean, tabular comparison Word document comparing Previous CODE-ACCORD vs New PAL-TF (SafeBuild New)."""

from __future__ import annotations

import json
from pathlib import Path

from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import nsdecls, qn
from docx.shared import Inches, Pt, RGBColor

ROOT = Path(__file__).resolve().parent
PREV_PATH = ROOT / "previous_results" / "summary.json"
NEW_PATH = ROOT / "results" / "summary_new.json"
FIG_DIR = ROOT / "results" / "figures"
OUT_PATH = ROOT / "report" / "ACCORD_Previous_vs_New_Tabular_Comparison.docx"


def _set_cell_bg(cell, hex_color: str) -> None:
    shading = parse_xml(f'<w:shd {nsdecls("w")} w:fill="{hex_color}"/>')
    cell._tc.get_or_add_tcPr().append(shading)


def _set_cell_margins(cell, top=90, bottom=90, left=130, right=130) -> None:
    tcPr = cell._tc.get_or_add_tcPr()
    tcMar = OxmlElement("w:tcMar")
    for side, val in (("top", top), ("bottom", bottom), ("left", left), ("right", right)):
        node = OxmlElement(f"w:{side}")
        node.set(qn("w:w"), str(val))
        node.set(qn("w:type"), "dxa")
        tcMar.append(node)
    tcPr.append(tcMar)


def _set_table_borders(table, color: str = "CBD5E1") -> None:
    tblPr = table._tbl.tblPr
    borders = parse_xml(
        f'<w:tblBorders {nsdecls("w")}>'
        f'<w:top w:val="single" w:sz="6" w:space="0" w:color="{color}"/>'
        f'<w:bottom w:val="single" w:sz="6" w:space="0" w:color="{color}"/>'
        f'<w:left w:val="single" w:sz="4" w:space="0" w:color="{color}"/>'
        f'<w:right w:val="single" w:sz="4" w:space="0" w:color="{color}"/>'
        f'<w:insideH w:val="single" w:sz="4" w:space="0" w:color="{color}"/>'
        f'<w:insideV w:val="single" w:sz="4" w:space="0" w:color="{color}"/>'
        f"</w:tblBorders>"
    )
    tblPr.append(borders)


def _add_styled_table(doc: Document, headers: list[str], rows: list[list[str]], highlight_rows: set[int] | None = None):
    highlight_rows = highlight_rows or set()
    table = doc.add_table(rows=1 + len(rows), cols=len(headers))
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    table.autofit = True
    _set_table_borders(table)

    # Header row
    hdr_cells = table.rows[0].cells
    for i, text in enumerate(headers):
        hdr_cells[i].text = ""
        _set_cell_bg(hdr_cells[i], "0F172A")
        _set_cell_margins(hdr_cells[i], top=110, bottom=110, left=130, right=130)
        p = hdr_cells[i].paragraphs[0]
        r = p.add_run(text)
        r.bold = True
        r.font.size = Pt(9.5)
        r.font.color.rgb = RGBColor(0xFF, 0xFF, 0xFF)

    # Data rows
    for r_idx, row in enumerate(rows):
        cells = table.rows[r_idx + 1].cells
        is_hl = r_idx in highlight_rows
        bg = "DBEAFE" if is_hl else ("F8FAFC" if r_idx % 2 == 1 else "FFFFFF")
        for c_idx, val in enumerate(row):
            cells[c_idx].text = ""
            _set_cell_bg(cells[c_idx], bg)
            _set_cell_margins(cells[c_idx])
            p = cells[c_idx].paragraphs[0]
            r = p.add_run(str(val))
            r.font.size = Pt(9)
            if is_hl or c_idx == 0:
                r.bold = True
            r.font.color.rgb = RGBColor(0x0F, 0x17, 0x2A)

    doc.add_paragraph()
    return table


def _add_highlight_box(doc: Document, title: str, body: str) -> None:
    tbl = doc.add_table(rows=1, cols=1)
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    _set_table_borders(tbl, color="2563EB")
    cell = tbl.rows[0].cells[0]
    _set_cell_bg(cell, "EFF6FF")
    _set_cell_margins(cell, top=140, bottom=140, left=180, right=180)
    p = cell.paragraphs[0]
    r_title = p.add_run(title + "\n")
    r_title.bold = True
    r_title.font.size = Pt(11)
    r_title.font.color.rgb = RGBColor(0x1D, 0x4E, 0xD8)
    r_body = p.add_run(body)
    r_body.font.size = Pt(9.5)
    r_body.font.color.rgb = RGBColor(0x0F, 0x17, 0x2A)
    doc.add_paragraph()


def _add_section_heading(doc: Document, text: str) -> None:
    h = doc.add_heading(text, level=1)
    for run in h.runs:
        run.font.color.rgb = RGBColor(0x0F, 0x17, 0x2A)


def build_doc() -> Path:
    prev = json.loads(PREV_PATH.read_text(encoding="utf-8"))
    new = json.loads(NEW_PATH.read_text(encoding="utf-8"))

    doc = Document()
    for section in doc.sections:
        section.top_margin = Inches(0.7)
        section.bottom_margin = Inches(0.7)
        section.left_margin = Inches(0.7)
        section.right_margin = Inches(0.7)

    normal = doc.styles["Normal"]
    normal.font.name = "Calibri"
    normal.font.size = Pt(10)

    # Title
    t = doc.add_paragraph()
    t.alignment = WD_ALIGN_PARAGRAPH.CENTER
    rt = t.add_run("CODE-ACCORD Paper: Previous vs. After Changes\n")
    rt.bold = True
    rt.font.size = Pt(18)
    rt.font.color.rgb = RGBColor(0x0F, 0x17, 0x2A)
    rs = t.add_run(
        "Tabular Comparison of Algorithms, Performance & Evaluation Scores, Key Findings, Research Gaps, and Evaluation Parameters"
    )
    rs.font.size = Pt(11)
    rs.font.color.rgb = RGBColor(0x47, 0x55, 0x69)

    meta = doc.add_paragraph()
    meta.alignment = WD_ALIGN_PARAGRAPH.CENTER
    rm = meta.add_run(
        "Reference Paper: Hettiarachchi et al., 'CODE-ACCORD: A Corpus of Building Regulatory Data for Rule Generation Towards Automatic Compliance Checking', "
        "Scientific Data (Nature), 2025 | DOI: 10.1038/s41597-024-04320-x\n"
        "Previous System: SafeBuild Standards (Baseline)  |  New System: SafeBuild New (PAL-TF)"
    )
    rm.font.size = Pt(9)
    rm.italic = True
    rm.font.color.rgb = RGBColor(0x33, 0x41, 0x55)

    # Highlight Main Algorithm Used
    _add_highlight_box(
        doc,
        "MAIN ALGORITHM USED (NEW SYSTEM): PAL-TF — Progressive Active Learning with Transformer Fine-Tuning & Hybrid Rule Validation",
        "The core algorithm introduced after modifying the CODE-ACCORD pipeline is PAL-TF, which unifies four technical upgrades: "
        "(1) Pretrained BERT + BiLSTM + Linear-Chain CRF for sequence-consistent Named Entity Recognition (NER), "
        "(2) Pretrained BERT Entity-Marker Contextual Pooling ([CLS; E1; E2; MID]) + Residual MLP + Class-Weighted Focal Loss (gamma = 2.0) for Relation Extraction (RE), "
        "(3) Confidence-Aware Progressive Active Learning (High >= 85%, Medium 60–84%, Low < 60%) with uncertainty + entropy + rare-class priority acquisition across 4 rounds, and "
        "(4) A 6-Check Hybrid Rule-Based Constraint Validator that verifies argument existence, type compatibility, numerical units, comparison operands, contradiction freedom, and source traceability.",
    )

    # =========================================================================
    # SECTION 1: ALGORITHMS USED (PREVIOUS VS NEW)
    # =========================================================================
    _add_section_heading(doc, "1. Algorithms Used: Previous vs. New (After Changes)")
    alg_rows = [
        [
            "Main End-to-End Algorithm",
            "Paper: Manual/Semi-automated corpus annotation pipeline (no neural model shipped).\n"
            "Previous SafeBuild Standards: Single-pass supervised classical ML pipeline.",
            "PAL-TF (Progressive Active Learning with Transformer Fine-Tuning & Hybrid Rule Validation) — iterative 4-round active learning + deep contextual sequence/relation models + symbolic rule verification.",
            "Replaces static single-pass classical ML with an iterative, confidence-aware transformer + symbolic hybrid framework.",
        ],
        [
            "Named Entity Recognition (NER)",
            "Previous Baseline: Independent token-level L2-regularized Logistic Regression with hand-crafted lexical/window features (no sequence transition constraints).",
            "Improvement 1: Pretrained Google BERT-Small (google/bert_uncased_L-4_H-512_A-8) + 1-Layer BiLSTM (hidden=128) + Linear-Chain CRF (exact Forward-Backward NLL loss & Viterbi decoding).",
            "Captures deep contextual semantics and enforces valid IOB tag transitions (eliminates illegal I-tag starts).",
        ],
        [
            "Relation Extraction (RE)",
            "Previous Baseline: TF-IDF character/word n-grams + Linear Logistic Regression with balanced class weights.",
            "Improvement 2: Pretrained BERT Entity-Span Contextual Pooling ([h_CLS; h_E1; h_E2; h_MID]) + Residual MLP + Class-Weighted Focal Loss (gamma = 2.0).",
            "Models entity-pair syntax/semantics directly and focuses gradient updates on hard & rare regulatory relations.",
        ],
        [
            "Learning & Data Selection Strategy",
            "Passive single-shot training on the full labeled training split without uncertainty estimation or human-in-the-loop triage.",
            "Improvement 3: Confidence-Aware Active Learning (PAL-TF) — routes predictions into High (>=85%), Medium (60–84%), and Low (<60%) tiers and queries uncertain/high-entropy/rare-class samples across Rounds 0→3.",
            "Reduces expert annotation burden while monotonically improving test F1 across rounds.",
        ],
        [
            "Post-Extraction Rule Validation",
            "None — raw predicted triples were emitted without checking units, operand types, or contradictions.",
            "Improvement 4: Hybrid Symbolic Rule-Based Constraint Validator with 6 deterministic checks (argument existence, type compatibility, numerical units, comparison operands, contradiction-free, source traceability).",
            "Guarantees machine-executable, auditable, and logically consistent building compliance rules.",
        ],
    ]
    _add_styled_table(
        doc,
        ["Pipeline Component", "Previous (Paper & SafeBuild Standards)", "New (SafeBuild New — After Changes)", "Key Technical Upgrade"],
        alg_rows,
        highlight_rows={0},
    )

    # =========================================================================
    # SECTION 2: PERFORMANCE & EVALUATION (SCORE + PAPER REFERENCE)
    # =========================================================================
    _add_section_heading(doc, "2. Performance & Evaluation Based on Score and Paper Reference")

    p_cmp = new["comparison"]["previous"]
    n_cmp = new["comparison"]["new"]
    ner_ci = new["ner"]["bootstrap"]["micro_f1"]["ci95"]
    re_ci = new["relation"]["bootstrap_macro_f1"]["ci95"]

    perf_rows = [
        [
            "NER Exact-Span Micro-F1",
            "Dataset paper reports corpus & IAA (no neural NER benchmark).\nPrevious SafeBuild: 0.339",
            f"{n_cmp['ner_micro_f1']:.3f}  (95% CI: [{ner_ci[0]:.3f}, {ner_ci[1]:.3f}])",
            f"+{n_cmp['ner_micro_f1'] - p_cmp['ner_micro_f1']:.3f} (+{(n_cmp['ner_micro_f1'] - p_cmp['ner_micro_f1']) / p_cmp['ner_micro_f1'] * 100:.1f}%)",
            "H1 Rejected H0 (p < 0.001, Paired Bootstrap)",
        ],
        [
            "NER Exact-Span Macro-F1",
            "Previous SafeBuild: 0.417",
            f"{n_cmp['ner_macro_f1']:.3f}",
            f"+{n_cmp['ner_macro_f1'] - p_cmp['ner_macro_f1']:.3f} (+{(n_cmp['ner_macro_f1'] - p_cmp['ner_macro_f1']) / p_cmp['ner_macro_f1'] * 100:.1f}%)",
            "All 4 entity types improved strongly",
        ],
        [
            "NER Token Accuracy",
            "Previous SafeBuild: 0.621",
            f"{n_cmp['ner_token_acc']:.3f}",
            f"+{n_cmp['ner_token_acc'] - p_cmp['ner_token_acc']:.3f} (+{(n_cmp['ner_token_acc'] - p_cmp['ner_token_acc']) / p_cmp['ner_token_acc'] * 100:.1f}%)",
            f"H2 Rejected H0 (McNemar chi2 = {new['comparison']['ner_mcnemar_vs_prev']['statistic']:.2f}, p = 4.32e-122)",
        ],
        [
            "RE Overall Accuracy",
            "Dataset paper provides 10-class relation corpus (no RE model).\nPrevious SafeBuild: 0.561",
            f"{n_cmp['re_accuracy']:.3f}",
            f"+{n_cmp['re_accuracy'] - p_cmp['re_accuracy']:.3f} (+{(n_cmp['re_accuracy'] - p_cmp['re_accuracy']) / p_cmp['re_accuracy'] * 100:.1f}%)",
            f"H5 Rejected H0 (McNemar chi2 = {new['comparison']['re_mcnemar_vs_prev']['statistic']:.2f}, p = 1.18e-16)",
        ],
        [
            "RE Macro-F1 (10 classes)",
            "Previous SafeBuild: 0.432",
            f"{n_cmp['re_macro_f1']:.3f}  (95% CI: [{re_ci[0]:.3f}, {re_ci[1]:.3f}])",
            f"+{n_cmp['re_macro_f1'] - p_cmp['re_macro_f1']:.3f} (+{(n_cmp['re_macro_f1'] - p_cmp['re_macro_f1']) / p_cmp['re_macro_f1'] * 100:.1f}%)",
            "H3 Rejected H0 (p < 0.001, Paired Bootstrap)",
        ],
        [
            "RE Weighted-F1",
            "Previous SafeBuild: 0.566",
            f"{n_cmp['re_weighted_f1']:.3f}",
            f"+{n_cmp['re_weighted_f1'] - p_cmp['re_weighted_f1']:.3f} (+{(n_cmp['re_weighted_f1'] - p_cmp['re_weighted_f1']) / p_cmp['re_weighted_f1'] * 100:.1f}%)",
            "H4 Rejected H0 (p < 0.001, Paired Bootstrap)",
        ],
    ]
    _add_styled_table(
        doc,
        ["Evaluation Metric", "Paper Reference / Previous Score", "New Score (PAL-TF)", "Gain (Abs / Rel)", "Statistical Significance"],
        perf_rows,
        highlight_rows={0, 4},
    )

    # Sub-table: Per-Entity F1 Comparison
    p_ent = prev["ner"]["model"]["per_type"]
    n_ent = new["ner"]["model"]["per_type"]
    ent_rows = []
    for et in ("object", "property", "quality", "value"):
        pf = p_ent[et]["f1"]
        nf = n_ent[et]["f1"]
        ent_rows.append([
            et.capitalize(),
            str(n_ent[et]["support"]),
            f"{pf:.3f}",
            f"{nf:.3f}",
            f"+{nf - pf:.3f} (+{(nf - pf) / max(pf, 1e-9) * 100:.1f}%)",
        ])
    p_sub = doc.add_paragraph()
    r_sub = p_sub.add_run("Table 2b. Per-Entity Exact-Span F1 Comparison (Official Held-Out Test Split, 173 sentences / 780 gold spans)")
    r_sub.bold = True
    r_sub.font.size = Pt(9.5)
    _add_styled_table(doc, ["Entity Type", "Test Support", "Previous F1 (LR)", "New F1 (BERT+BiLSTM+CRF)", "Improvement"], ent_rows)

    # Sub-table: PAL-TF Active Learning Progression
    al_ner = new["ner"]["active_learning"]
    al_re = new["relation"]["active_learning"]
    al_rows = []
    for i in range(min(len(al_ner), len(al_re))):
        al_rows.append([
            f"Round {i}",
            f"{al_ner[i]['train_size']} train / {al_ner[i]['pool_size']} pool",
            f"{al_ner[i]['test_f1']:.3f}",
            f"{al_re[i]['train_size']} train / {al_re[i]['pool_size']} pool",
            f"{al_re[i]['test_f1']:.3f}",
        ])
    p_al = doc.add_paragraph()
    r_al = p_al.add_run("Table 2c. Main Algorithm (PAL-TF) Progressive Active Learning Trajectory Across Rounds 0 to 3")
    r_al.bold = True
    r_al.font.size = Pt(9.5)
    _add_styled_table(
        doc,
        ["PAL-TF Round", "NER Labeled / Pool", "NER Test Micro-F1", "RE Labeled / Pool", "RE Test Macro-F1"],
        al_rows,
        highlight_rows={len(al_rows) - 1},
    )

    # Embed key charts if present
    for fig_name, caption in [
        ("overall_benchmark_bar.png", "Figure 1: Overall Benchmark Comparison — Previous SafeBuild Standards vs. SafeBuild New (PAL-TF)."),
        ("active_learning_curve.png", "Figure 2: PAL-TF Progressive Active Learning Curves (NER Micro-F1 & RE Macro-F1 across Rounds 0–3)."),
    ]:
        fpath = FIG_DIR / fig_name
        if fpath.exists():
            p_img = doc.add_paragraph()
            p_img.alignment = WD_ALIGN_PARAGRAPH.CENTER
            p_img.add_run().add_picture(str(fpath), width=Inches(6.2))
            p_cap = doc.add_paragraph()
            p_cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
            rc = p_cap.add_run(caption)
            rc.italic = True
            rc.font.size = Pt(8.5)
            rc.font.color.rgb = RGBColor(0x47, 0x55, 0x69)

    # =========================================================================
    # SECTION 3: KEY FINDINGS & RESEARCH GAP
    # =========================================================================
    _add_section_heading(doc, "3. Key Findings and Research Gaps")
    gap_rows = [
        [
            "RG1: Lack of Contextual Sequence Modeling",
            "CODE-ACCORD provides annotated data but no neural baseline; independent token-level LR ignores long-range regulatory syntax and IOB tag transition legality.",
            "BERT + BiLSTM + Linear-Chain CRF enforces globally valid IOB boundaries and contextual token representations.",
            "NER exact-span micro-F1 surged from 0.339 to 0.640 (+88.8% relative) and token accuracy jumped from 0.621 to 0.828.",
        ],
        [
            "RG2: Severe Class Imbalance in Regulatory Relations",
            "CODE-ACCORD has 10 relation classes with heavy skew (e.g., 'none', 'selection', 'less_equal' vs rare comparison operators), causing standard TF-IDF+LR to underperform on minority relations (macro-F1 = 0.432).",
            "BERT Entity-Marker contextual pooling ([CLS; E1; E2; MID]) + Residual MLP + Class-Weighted Focal Loss (gamma = 2.0).",
            "RE macro-F1 rose from 0.432 to 0.625 (+44.7% relative) and accuracy rose from 0.561 to 0.714 (+27.3%).",
        ],
        [
            "RG3: High Expert Annotation Cost & No Uncertainty Triage",
            "Building-code annotation requires domain experts; passive training treats all sentences equally and provides no confidence score to separate safe auto-approvals from uncertain clauses.",
            "PAL-TF Confidence-Aware Active Learning with calibrated thresholds (High >= 85%, Medium 60–84%, Low < 60%) and uncertainty + entropy + rare-class sampling.",
            "Even at Round 0 (45% of NER data, 38% of RE data), PAL-TF already outperformed the full-dataset previous baseline (NER 0.561 vs 0.339; RE 0.497 vs 0.432).",
        ],
        [
            "RG4: Unverified / Non-Executable Extracted Rules",
            "Raw neural or statistical predictions can emit malformed triples (missing units, incompatible entity types, or contradictory inequalities) unsafe for Automated Compliance Checking (ACC).",
            "6-Check Hybrid Symbolic Rule-Based Constraint Validator (existence, type compatibility, units, comparison operands, contradiction-free, source traceability).",
            "Every extracted rule is deterministically audited and formatted into canonical, traceable compliance rules with explicit pass/fail diagnostics.",
        ],
        [
            "RG5: Missing Statistical Rigor in Model Comparison",
            "Single-point accuracy reports fail to establish whether gains are statistically significant on limited regulatory corpora (862 sentences).",
            "1,000-round Paired Bootstrap (95% CIs) + continuity-corrected McNemar tests across all 5 hypotheses (H1–H5).",
            "All 5 hypotheses rejected H0 at p < 0.001 (McNemar p = 4.32e-122 for NER, p = 1.18e-16 for RE).",
        ],
    ]
    _add_styled_table(
        doc,
        ["Research Gap", "Limitation in Previous Paper / Baseline", "Solution in New System (PAL-TF)", "Key Empirical Finding"],
        gap_rows,
    )

    # =========================================================================
    # SECTION 4: EVALUATION PARAMETERS
    # =========================================================================
    _add_section_heading(doc, "4. Evaluation Parameters")
    param_rows = [
        [
            "Dataset & Split Protocol",
            "Official CODE-ACCORD Corpus (862 sentences, 4,297 entities across 4 types; 4,329 relation pairs across 10 types); stratified 80/20 train/test split (689/173 NER; 3,463/866 RE).",
            "Ensures exact apples-to-apples comparison between Previous SafeBuild Standards and SafeBuild New.",
        ],
        [
            "NER Exact-Span Precision, Recall, Micro-F1 & Macro-F1",
            "Strict span-level matching requiring exact start/end token boundaries AND exact entity type (object, property, quality, value).",
            "Primary benchmark for boundary + label accuracy in regulatory entity extraction.",
        ],
        [
            "NER Token-Level Accuracy",
            "Fraction of individual tokens across the 173 held-out test sentences assigned the exact gold IOB tag.",
            "Used for paired token-level McNemar significance testing (H2).",
        ],
        [
            "RE Accuracy, Macro-F1 & Weighted-F1",
            "Multi-class classification metrics over all 10 CODE-ACCORD relation types (including 'none' and rare comparison operators).",
            "Macro-F1 directly measures minority-class recovery under class imbalance; Weighted-F1 reflects overall corpus distribution.",
        ],
        [
            "Paired Bootstrap 95% Confidence Interval",
            "1,000-resample paired sentence/pair bootstrap computing mean delta, 95% CI, and one-sided p-value (H1, H3, H4).",
            "Quantifies statistical uncertainty and proves gains are not due to random split variance.",
        ],
        [
            "McNemar's Test (Continuity-Corrected)",
            "Paired contingency test comparing (new right, old wrong) vs. (new wrong, old right) with chi-square statistic and p-value (H2, H5).",
            "Verifies statistically significant per-item accuracy improvement over the previous baseline.",
        ],
        [
            "PAL-TF Confidence & Entropy Thresholds",
            "Length-normalized CRF sequence probability / softmax max probability, predictive Shannon entropy, and 3-tier routing: High >= 0.85, Medium [0.60, 0.85), Low < 0.60.",
            "Controls human-in-the-loop expert review routing and active learning acquisition priority.",
        ],
        [
            "Hybrid Rule Validation Parameters (6 Checks)",
            "Binary pass/fail audit on: (1) Argument Existence, (2) Type Compatibility, (3) Numerical Units, (4) Comparison Operands, (5) Contradiction-Free, (6) Source Traceability.",
            "Measures structural safety, executability, and auditability of generated compliance rules.",
        ],
    ]
    _add_styled_table(
        doc,
        ["Evaluation Parameter", "Definition / Configuration", "Role in Evaluation"],
        param_rows,
    )

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    doc.save(str(OUT_PATH))
    return OUT_PATH


if __name__ == "__main__":
    out = build_doc()
    print(f"Saved: {out}")
