# SafeBuild New (PAL-TF)

Upgraded implementation of CODE-ACCORD (Hettiarachchi et al., *Scientific Data*, 2025, DOI: `10.1038/s41597-024-04320-x`) introducing the **PAL-TF** algorithm:

1. **Improvement 1 — BERT + BiLSTM + CRF Entity Recognition** (`safebuild_new/bert_ner.py`, `safebuild_new/crf.py`)
2. **Improvement 2 — BERT Entity-Marker Relation Classification with Class-Weighted Focal Loss** (`safebuild_new/bert_re.py`)
3. **Improvement 3 — Confidence-Aware Active Learning** (`safebuild_new/active_learning.py`, `T_high = 0.85`, `T_low = 0.60`)
4. **Improvement 4 — Hybrid 6-Check Rule-Based Constraint Validation** (`safebuild_new/rule_validator.py`)

## Run PAL-TF Training, Evaluation & Word Report

```bash
python -u run_paltf.py
```

Generates:
- `checkpoints/bert_ner.pt` and `checkpoints/bert_re.pt`
- `results/summary_new.json` and `results/figures/*.png`
- `report/SafeBuild_New_PAL-TF_Comparison_Report.docx`

## Launch SafeBuild New Website

```bash
python web/server.py
```

Then open `http://localhost:8787/` or `http://safebuildnew.localhost:8787/`.
