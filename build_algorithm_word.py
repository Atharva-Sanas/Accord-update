"""Build the CODE-ACCORD algorithm Word file: previous, modified, and newly added.

The document quotes the algorithms that are actually in the project, with
pseudocode beside the Python that implements them.
"""

from __future__ import annotations

from pathlib import Path

from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_LINE_SPACING
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Inches, Pt, RGBColor

ROOT = Path(r"c:\Users\SHREE\3D Objects")
PREV = ROOT / "accord_new" / "safebuild"
NEW = ROOT / "accord_update" / "safebuild_new"
OUT = ROOT / "accord_update" / "CODE_ACCORD_Previous_Modified_and_New_Algorithms.docx"

NAVY = RGBColor(0x1B, 0x3A, 0x4B)
TEAL = RGBColor(0x0F, 0x6E, 0x6E)
BROWN = RGBColor(0x7A, 0x4E, 0x12)
GREEN = RGBColor(0x1E, 0x5C, 0x38)
BODY = RGBColor(0x1F, 0x29, 0x37)
MUTED = RGBColor(0x4B, 0x55, 0x63)


def _set_run_font(run, name: str, size: float, bold=False, italic=False, color=BODY):
    run.bold = bold
    run.italic = italic
    run.font.name = name
    run.font.size = Pt(size)
    run.font.color.rgb = color
    rpr = run._element.get_or_add_rPr()
    rfonts = rpr.find(qn("w:rFonts"))
    if rfonts is None:
        rfonts = OxmlElement("w:rFonts")
        rpr.append(rfonts)
    rfonts.set(qn("w:ascii"), name)
    rfonts.set(qn("w:hAnsi"), name)
    rfonts.set(qn("w:cs"), name)


def _shade_p(paragraph, fill: str):
    ppr = paragraph._p.get_or_add_pPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:val"), "clear")
    shd.set(qn("w:fill"), fill)
    ppr.append(shd)


def _shade_cell(cell, fill: str):
    tcpr = cell._tc.get_or_add_tcPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:val"), "clear")
    shd.set(qn("w:fill"), fill)
    tcpr.append(shd)


def _set_cell_border(cell):
    tcpr = cell._tc.get_or_add_tcPr()
    tc_borders = OxmlElement("w:tcBorders")
    for edge in ("top", "left", "bottom", "right"):
        el = OxmlElement(f"w:{edge}")
        el.set(qn("w:val"), "single")
        el.set(qn("w:sz"), "4")
        el.set(qn("w:color"), "D0D7DE")
        tc_borders.append(el)
    tcpr.append(tc_borders)


def _keep_with_next(paragraph):
    ppr = paragraph._p.get_or_add_pPr()
    kwn = OxmlElement("w:keepNext")
    ppr.append(kwn)


def add_page_number(paragraph):
    run = paragraph.add_run()
    begin = OxmlElement("w:fldChar")
    begin.set(qn("w:fldCharType"), "begin")
    instr = OxmlElement("w:instrText")
    instr.set(qn("xml:space"), "preserve")
    instr.text = " PAGE "
    end = OxmlElement("w:fldChar")
    end.set(qn("w:fldCharType"), "end")
    run._r.append(begin)
    run._r.append(instr)
    run._r.append(end)
    _set_run_font(run, "Calibri", 9, color=MUTED)


def h(doc, text, level):
    p = doc.add_heading(text, level=level)
    color = {1: NAVY, 2: TEAL, 3: BROWN}.get(level, NAVY)
    size = {1: 16, 2: 13, 3: 12}.get(level, 12)
    for run in p.runs:
        _set_run_font(run, "Calibri", size, bold=True, color=color)
    p.paragraph_format.space_before = Pt(14 if level == 1 else 10)
    p.paragraph_format.space_after = Pt(6)
    return p


def body(doc, text, *, bold=False, italic=False, size=11, space_after=8, color=BODY):
    p = doc.add_paragraph()
    p.paragraph_format.space_after = Pt(space_after)
    p.paragraph_format.space_before = Pt(0)
    p.paragraph_format.line_spacing = 1.12
    run = p.add_run(text)
    _set_run_font(run, "Calibri", size, bold=bold, italic=italic, color=color)
    return p


def rich(doc, parts, *, space_after=8):
    """parts is a list of (text, bold, italic, color or None)."""
    p = doc.add_paragraph()
    p.paragraph_format.space_after = Pt(space_after)
    p.paragraph_format.line_spacing = 1.12
    for text, bold, italic, color in parts:
        run = p.add_run(text)
        _set_run_font(run, "Calibri", 11, bold=bold, italic=italic, color=color or BODY)
    return p


def bullets(doc, items):
    for item in items:
        p = doc.add_paragraph(style="List Bullet")
        p.clear()
        p.paragraph_format.space_after = Pt(2)
        p.paragraph_format.space_before = Pt(1)
        run = p.add_run(item)
        _set_run_font(run, "Calibri", 11, color=BODY)


def numbered(doc, items):
    for item in items:
        p = doc.add_paragraph(style="List Number")
        p.clear()
        p.paragraph_format.space_after = Pt(2)
        run = p.add_run(item)
        _set_run_font(run, "Calibri", 11, color=BODY)


def caption(doc, text):
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(8)
    p.paragraph_format.space_after = Pt(2)
    _keep_with_next(p)
    run = p.add_run(text)
    _set_run_font(run, "Calibri", 10, bold=True, italic=True, color=TEAL)
    return p


def code_block(doc, text: str, fill="F4F7F8"):
    lines = text.replace("\t", "    ").rstrip("\n").split("\n")
    for i, line in enumerate(lines):
        p = doc.add_paragraph()
        p.paragraph_format.space_before = Pt(0)
        p.paragraph_format.space_after = Pt(0)
        p.paragraph_format.line_spacing = 1.0
        p.paragraph_format.left_indent = Cm(0.2)
        p.paragraph_format.right_indent = Cm(0.1)
        if i == 0:
            p.paragraph_format.space_before = Pt(2)
        if i == len(lines) - 1:
            p.paragraph_format.space_after = Pt(8)
        run = p.add_run(line if line else " ")
        _set_run_font(run, "Consolas", 8, color=RGBColor(0x1A, 0x1A, 0x1A))
        _shade_p(p, fill)


def source_block(doc, path: Path, start: int, end: int, title: str):
    lines = path.read_text(encoding="utf-8").splitlines()
    snippet = "\n".join(f"{n:4d}  {lines[n - 1]}" for n in range(start, end + 1))
    caption(doc, title)
    code_block(doc, snippet, fill="F7F5F2")


def pseudo(doc, text: str, title: str):
    caption(doc, title)
    code_block(doc, text, fill="EAF3F3")


def table(doc, headers, rows, col_widths=None):
    tbl = doc.add_table(rows=1 + len(rows), cols=len(headers))
    tbl.style = "Table Grid"
    tbl.autofit = True
    for j, header in enumerate(headers):
        cell = tbl.rows[0].cells[j]
        cell.text = ""
        p = cell.paragraphs[0]
        run = p.add_run(header)
        _set_run_font(run, "Calibri", 9, bold=True, color=RGBColor(0xFF, 0xFF, 0xFF))
        _shade_cell(cell, "1B3A4B")
        _set_cell_border(cell)
    for i, row in enumerate(rows):
        for j, value in enumerate(row):
            cell = tbl.rows[i + 1].cells[j]
            cell.text = ""
            p = cell.paragraphs[0]
            run = p.add_run(value)
            _set_run_font(run, "Calibri", 9, color=BODY)
            if i % 2 == 1:
                _shade_cell(cell, "F4F7F8")
            _set_cell_border(cell)
    if col_widths:
        for row in tbl.rows:
            for j, width in enumerate(col_widths):
                row.cells[j].width = Inches(width)
    doc.add_paragraph().paragraph_format.space_after = Pt(4)
    return tbl


def meta_line(doc, label, value):
    p = doc.add_paragraph()
    p.paragraph_format.space_after = Pt(2)
    p.paragraph_format.space_before = Pt(0)
    a = p.add_run(label + "  ")
    _set_run_font(a, "Calibri", 11, bold=True, color=NAVY)
    b = p.add_run(value)
    _set_run_font(b, "Calibri", 11, color=BODY)


def build():
    doc = Document()
    section = doc.sections[0]
    section.page_width = Cm(21.0)
    section.page_height = Cm(29.7)
    section.left_margin = Cm(1.7)
    section.right_margin = Cm(1.7)
    section.top_margin = Cm(1.6)
    section.bottom_margin = Cm(1.6)
    section.header_distance = Cm(0.6)
    section.footer_distance = Cm(0.5)

    header = section.header.paragraphs[0]
    header.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    run = header.add_run("CODE-ACCORD  ·  SafeBuild Standards algorithms")
    _set_run_font(run, "Calibri", 9, color=MUTED)

    footer = section.footer.paragraphs[0]
    footer.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = footer.add_run("Previous, modified, and newly added algorithms   ·   Page ")
    _set_run_font(run, "Calibri", 9, color=MUTED)
    add_page_number(footer)

    normal = doc.styles["Normal"]
    normal.font.name = "Calibri"
    normal.font.size = Pt(11)
    normal.font.color.rgb = BODY

    # ------------------------------------------------------------------ cover
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.LEFT
    p.paragraph_format.space_before = Pt(18)
    run = p.add_run("CODE-ACCORD")
    _set_run_font(run, "Calibri", 12, bold=True, color=TEAL)

    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(4)
    p.paragraph_format.space_after = Pt(4)
    run = p.add_run("Previous, modified, and newly added algorithms")
    _set_run_font(run, "Calibri", 22, bold=True, color=NAVY)

    p = doc.add_paragraph()
    run = p.add_run(
        "How the CODE-ACCORD paper was implemented, which algorithms were "
        "replaced, and which algorithms were added afterwards"
    )
    _set_run_font(run, "Calibri", 12, italic=True, color=MUTED)

    body(
        doc,
        "SafeBuild Standards reads a building-regulation sentence and writes the "
        "machine-readable rule defined by CODE-ACCORD (Hettiarachchi et al., "
        "Scientific Data, 2025). This file records three layers of that work: "
        "the algorithms in the first implementation, the algorithms that were "
        "changed for the same paper and the same dataset, and the algorithms "
        "that did not exist in the first system. Every algorithm is given as "
        "pseudocode and as the Python that runs in the project.",
    )

    meta_line(doc, "Paper", "CODE-ACCORD: A Corpus of Building Regulatory Data for Rule Generation towards Automatic Compliance Checking")
    meta_line(doc, "DOI", "10.1038/s41597-024-04320-x")
    meta_line(doc, "Dataset", "https://github.com/Accord-Project/CODE-ACCORD/   (official train.csv and test.csv, 80/20 stratified split)")
    meta_line(doc, "Corpus", "862 sentences, 4,297 entities, 4,329 relations")
    meta_line(doc, "First implementation", r"c:\Users\SHREE\3D Objects\accord_new\safebuild")
    meta_line(doc, "Changed implementation", r"c:\Users\SHREE\3D Objects\accord_update\safebuild_new")
    meta_line(doc, "This file", str(OUT))

    h(doc, "1. How to read this file", 1)
    body(
        doc,
        "Three words are used in a fixed way. They are not interchangeable.",
    )
    bullets(
        doc,
        [
            "Previous means an algorithm in the first SafeBuild Standards system. That system carries out the preparation, labels, markup, and splits published in the CODE-ACCORD paper. The paper does not publish a trained model, so the first system uses logistic regression for the two labelling tasks (entities and relations).",
            "Modified means the same labelling job on the same CODE-ACCORD files, with the learning algorithm replaced. Entity recognition was replaced. Relation classification was replaced.",
            "Newly added means a step the first system did not have: the linear-chain CRF layer, class-weighted focal loss, confidence-aware active learning, and the six-check rule validator.",
        ],
    )
    body(
        doc,
        "Pseudocode is printed on a teal background. Python taken from the project is printed on a warm background, with the file path and line numbers. Those line numbers match the source files on this computer.",
    )
    body(
        doc,
        "The paper is a data descriptor. It fixes the text cleanup, the keyword lists, the self-contained sentence definition, the four entity types, the IOB tag scheme, the ten relation names, the <e1> and <e2> markup, and the official train and test files. It does not fix a neural network, a logistic-regression penalty, or an active-learning schedule. Those choices are named below as implementation choices, separate from the paper's procedure.",
    )

    h(doc, "2. One map of every algorithm", 1)
    body(
        doc,
        "Both systems read the same sentences and write the same kind of rule: an entity span with a type, a relation between two entities, and a logical form that keeps the CODE-ACCORD relation name. The middle of the pipeline is what changed.",
    )
    table(
        doc,
        ["Pipeline step", "Previous algorithm", "What it became", "Kind"],
        [
            [
                "Text cleanup",
                "Remove line-break hyphens, line breaks, and repeated spaces",
                "Same algorithm",
                "Kept",
            ],
            [
                "Sentence split",
                "NLTK English sentence tokeniser",
                "Same algorithm",
                "Kept",
            ],
            [
                "Word tokens",
                "NLTK word_tokenize",
                "Same algorithm",
                "Kept",
            ],
            [
                "Sentence filter",
                "Quantitative, subjective, and deontic keyword lists from the paper",
                "Same algorithm",
                "Kept",
            ],
            [
                "Self-contained check",
                "Flag external references and unresolved co-reference",
                "Same algorithm",
                "Kept",
            ],
            [
                "Entity recognition",
                "Local token features + multinomial logistic regression + IOB repair",
                "BERT word embeddings + BiLSTM + linear-chain CRF + Viterbi",
                "Modified",
            ],
            [
                "Relation classification",
                "Context string around <e1> and <e2> + TF-IDF + logistic regression",
                "BERT pooling of [CLS], entity 1, entity 2, and the text between them + MLP + focal loss",
                "Modified",
            ],
            [
                "How the model is trained",
                "One fit on the whole official training file",
                "Seed set, then three rounds that query uncertain and rare examples",
                "Newly added",
            ],
            [
                "Confidence",
                "Softmax probability of the chosen class",
                "CRF sequence confidence and class probability, then High / Medium / Low",
                "Newly added",
            ],
            [
                "Rule writing",
                "Knowledge-graph edge and logical form. none relations are dropped",
                "Same logical form, then six symbolic checks that accept or reject the rule",
                "Compiler kept, validator added",
            ],
        ],
        col_widths=[1.4, 1.9, 2.2, 1.2],
    )

    h(doc, "3. Labels that both systems share", 1)
    body(
        doc,
        "These inventories come from the paper and the annotation strategy. Neither implementation changes them.",
    )
    bullets(
        doc,
        [
            "Sentence labels: complete-regulatory, other.",
            "Entity types: object, property, quality, value. Token tags use IOB, so each type has a B- tag and an I- tag, plus O for tokens outside an entity.",
            "Relation labels: selection, necessity, part-of, not-part-of, greater, greater-equal, equal, less-equal, less, and none.",
            "A span match requires the same start token, the same end token, and the same entity type. That is the match used for the paper's inter-annotator agreement.",
            "In a relation row, <e1> is the earlier entity in the sentence and <e2> is the later entity.",
        ],
    )
    source_block(
        doc,
        PREV / "config.py",
        19,
        67,
        "Previous source — label lists and the paper's keyword lists (accord_new/safebuild/config.py, lines 19–67)",
    )

    # =====================================================================
    h(doc, "4. Previous algorithms", 1)
    body(
        doc,
        "This part is the first implementation of the CODE-ACCORD paper, in the folder accord_new. The preparation steps follow the paper. The two classifiers are the models that first system trained on the official splits.",
    )

    h(doc, "4.1  Previous algorithm P1 — clean the regulation text", 2)
    meta_line(doc, "Status", "Previous. Kept unchanged in the updated system.")
    meta_line(doc, "Paper step", "Document parsing actions that apply to plain text.")
    meta_line(doc, "Source", r"accord_new\safebuild\preprocess.py, function clean_regulatory_text")
    body(
        doc,
        "Input is a block of regulation text. Output is one string. Line-break hyphens are deleted, line breaks become spaces, and repeated spaces collapse to one space. The updated website still calls this preparation before tagging.",
    )
    pseudo(
        doc,
        """Algorithm P1  CleanRegulatoryText(text)
Input: raw regulation text
Output: one cleaned string

1. Replace Windows and old Mac line endings with \\n
2. Delete a hyphen that sits at the end of a line
       (pattern: hyphen, optional spaces, newline, optional spaces)
3. Replace every remaining newline with a single space
4. Collapse two or more spaces or tabs into one space
5. Trim spaces at both ends
6. Return the cleaned string""",
        "Pseudocode P1",
    )
    source_block(
        doc,
        PREV / "preprocess.py",
        20,
        49,
        "Python P1 — accord_new/safebuild/preprocess.py, lines 20–49",
    )

    h(doc, "4.2  Previous algorithm P2 — split sentences and words", 2)
    meta_line(doc, "Status", "Previous. Kept unchanged.")
    meta_line(doc, "Paper step", "NLTK sentence tokeniser and NLTK word_tokenize, which is the tokeniser named for the corpus.")
    meta_line(doc, "Source", r"accord_new\safebuild\preprocess.py, functions split_sentences and word_tokens")
    body(
        doc,
        "The official CSV files already store processed_content as NLTK word tokens. When a user pastes a new paragraph, the system splits it the same way so the tagger sees the same kind of tokens the corpus used.",
    )
    pseudo(
        doc,
        """Algorithm P2  SplitAndTokenise(cleaned_text)
Input: cleaned text
Output: a list of sentences, each with a token list

1. sentences ← NLTK sent_tokenize(cleaned_text)
2. Drop empty sentences
3. For each sentence s:
       tokens(s) ← NLTK word_tokenize(s)
4. Return the sentences and their tokens""",
        "Pseudocode P2",
    )
    source_block(
        doc,
        PREV / "preprocess.py",
        86,
        95,
        "Python P2 — accord_new/safebuild/preprocess.py, lines 86–95",
    )

    h(doc, "4.3  Previous algorithm P3 — keyword filter", 2)
    meta_line(doc, "Status", "Previous. Kept unchanged.")
    meta_line(doc, "Paper step", "Automatic sentence filter before manual curation.")
    meta_line(doc, "Source", r"accord_new\safebuild\preprocess.py, function keyword_filter")
    body(
        doc,
        "A sentence passes when at least one of the three published groups matches as a whole word or phrase. The groups are quantitative, subjective, and deontic. Passing the filter does not by itself make the sentence a regulation. In the paper, a person still curates the candidates.",
    )
    body(doc, "Quantitative keywords: less than, greater than, equal, at least, higher than, more than, lower than.", space_after=2)
    body(doc, "Subjective keywords: should be, recommended, preferred, advisable.", space_after=2)
    body(doc, "Deontic keywords: must, shall, could, prohibit.", space_after=8)
    pseudo(
        doc,
        """Algorithm P3  KeywordFilter(sentence, Q, S, D)
Input: sentence; quantitative list Q; subjective list S; deontic list D
Output: passed, matched group names, and the hits inside each group

1. For each keyword k in Q, S, and D:
       record a hit if k occurs in sentence with a word boundary,
       ignoring letter case
2. groups ← the names quantitative, subjective, deontic
       whose hit list is not empty
3. passed ← groups is not empty
4. Return passed, groups, and the three hit lists""",
        "Pseudocode P3",
    )
    source_block(
        doc,
        PREV / "preprocess.py",
        98,
        124,
        "Python P3 — accord_new/safebuild/preprocess.py, lines 98–124",
    )

    h(doc, "4.4  Previous algorithm P4 — self-contained sentence decision", 2)
    meta_line(doc, "Status", "Previous. Kept unchanged.")
    meta_line(doc, "Paper step", "A regulation sentence must stand on its own.")
    meta_line(doc, "Source", r"accord_new\safebuild\preprocess.py, function self_contained_decision")
    body(
        doc,
        "The published labels were assigned by people. This algorithm only automates the two exclusion cues that can be read from the sentence string: a pointer to another section, table, figure, or document, and a pronoun or phrase whose referent is not in the sentence (this, these, as above, and similar openings). If either cue is present, the label is other. Otherwise the automatic label is complete-regulatory. Incomplete technical concepts still need a human reader, as in the original study.",
    )
    pseudo(
        doc,
        """Algorithm P4  SelfContained(sentence)
Input: one sentence
Output: label in {complete-regulatory, other}, and a list of reasons

1. reasons ← empty list
2. If the sentence cites a section, subsection, paragraph, chapter,
   appendix, annex, clause, table, figure, an approved document,
   "this decree", "referred to in", "as defined in", or "see section":
       append "reference to an external source"
3. If the sentence opens with this / these / those / such /
   the above / the following, or contains as above, as below,
   aforementioned, or referred to above:
       append "unresolved co-reference"
4. If reasons is empty:
       label ← complete-regulatory
   else:
       label ← other
5. Return label and reasons""",
        "Pseudocode P4",
    )
    source_block(
        doc,
        PREV / "preprocess.py",
        24,
        49,
        "Python P4 patterns — accord_new/safebuild/preprocess.py, lines 24–49 (the two detectors sit above the cleaner)",
    )
    source_block(
        doc,
        PREV / "preprocess.py",
        127,
        159,
        "Python P4 and the document driver — accord_new/safebuild/preprocess.py, lines 127–159",
    )

    h(doc, "4.5  Previous algorithm P5 — token features for entity tagging", 2)
    meta_line(doc, "Status", "Previous. This feature function is what the modified NER algorithm replaces.")
    meta_line(doc, "Role", "Turn one token, plus its neighbours, into a small set of strings a linear classifier can weight.")
    meta_line(doc, "Source", r"accord_new\safebuild\features.py, functions word_shape and token_feature_dict")
    body(
        doc,
        "The first entity tagger does not read the whole sentence as a sequence. For token i it builds one feature dictionary. A feature that is not in the always-kept set (bias, shape, digit, hyphen, capital, suffix, prefix) is dropped if it appears fewer than two times in the training tokens.",
    )
    bullets(
        doc,
        [
            "bias = 1, so the model has an intercept feature.",
            "w = the lower-case token. pw = the previous token, or <BOS>. nw = the next token, or <EOS>.",
            "s2 and s3 = the last two and last three characters. p2 = the first two characters.",
            "sh = a compressed shape: digits become d, capitals become X, small letters become x, then runs of the same symbol collapse. The shape is cut at 12 characters.",
            "digit, hyphen, and cap are 1 or 0.",
        ],
    )
    pseudo(
        doc,
        """Algorithm P5  TokenFeatures(tokens, i)
Input: token list, index i
Output: dictionary of feature name → string value

1. word ← tokens[i]
2. lower ← lowercase(word)
3. previous ← lowercase(tokens[i-1]) if i > 0 else "<BOS>"
4. next ← lowercase(tokens[i+1]) if i+1 exists else "<EOS>"
5. shape ← compress word:
       digit → d, uppercase → X, lowercase → x, other characters stay
       collapse repeated d, repeated X, and repeated x
       keep at most 12 characters
6. Return
       bias=1, w=lower, pw=previous, nw=next,
       s2=last 2 of lower, s3=last 3 of lower, p2=first 2 of lower,
       sh=shape,
       digit = 1 if word contains a digit else 0,
       hyphen = 1 if word contains "-" else 0,
       cap = 1 if word starts with an uppercase letter else 0""",
        "Pseudocode P5",
    )
    source_block(
        doc,
        PREV / "features.py",
        17,
        56,
        "Python P5 — accord_new/safebuild/features.py, lines 17–56",
    )

    h(doc, "4.6  Previous algorithm P6 — logistic regression", 2)
    meta_line(doc, "Status", "Previous. Shared by entity tagging and relation classification. Both uses were replaced.")
    meta_line(doc, "Source", r"accord_new\safebuild\modeling.py, functions _classifier, train_ner, predict_ner, train_relations, scores_from_weights")
    body(
        doc,
        "This is a multinomial logistic regression. scikit-learn 1.10 names the penalty strength alpha, with alpha = 1 / C. The first system sets C = 1, so alpha = 1. Class weights are balanced, so a rare label is not ignored because a frequent label has more rows. The solver is saga. The maximum number of iterations is 300. The tolerance is 0.001. The random seed is 42.",
    )
    body(
        doc,
        "For a feature vector x and a class c, the score is the intercept of c plus the sum of weight(c, j) times x(j). The predicted class is the class with the largest score. The probability is the softmax of the scores. On the website the same arithmetic runs from an exported table of coefficients, so the browser does not need scikit-learn.",
    )
    pseudo(
        doc,
        """Algorithm P6  LogisticRegressionTrain(X, y)
Input: sparse feature matrix X, label list y
Output: coefficient matrix W, intercept vector b, class list

Settings (implementation choices, not published in the paper):
    C = 1.0, so penalty alpha = 1.0
    class_weight = balanced
    solver = saga
    max_iter = 300
    tol = 0.001
    random_state = 42

1. Fit multinomial logistic regression on (X, y)
2. Store classes, W = coef, b = intercept

Algorithm P6-Predict  ScoresFromWeights(W, b, classes, active_features)
Input: one example as a map from feature name to a number
Output: predicted class, and the probability of that class

1. scores[c] ← b[c] for every class c
2. For each active feature (name, value):
       if name is a known column j:
           scores[c] ← scores[c] + W[c, j] * value
3. best ← class with the largest score
4. Shift scores by subtracting the largest score
5. probability(best) ← exp(score_best) / sum_c exp(score_c)
6. Return best and that probability""",
        "Pseudocode P6",
    )
    source_block(
        doc,
        PREV / "modeling.py",
        49,
        137,
        "Python P6 training — accord_new/safebuild/modeling.py, lines 49–137",
    )
    source_block(
        doc,
        PREV / "modeling.py",
        140,
        178,
        "Python P6 inference from the exported weight table — accord_new/safebuild/modeling.py, lines 140–178",
    )

    h(doc, "4.7  Previous algorithm P7 — entity recognition", 2)
    meta_line(doc, "Status", "Previous. Modified in section 6.1.")
    meta_line(doc, "Input", "Official entities/train.csv token rows and IOB labels. Evaluation uses entities/test.csv only.")
    meta_line(doc, "Output", "An IOB tag for every token, repaired so an I- tag cannot start an entity.")
    meta_line(doc, "Source", r"accord_new\safebuild\modeling.py train_ner and predict_ner; spans.py repair_iob")
    body(
        doc,
        "Training builds one feature dictionary per token (algorithm P5), drops rare word features, vectorises the dictionaries, and fits logistic regression (algorithm P6). Prediction does the same feature step, keeps only features the vectoriser knows, predicts a tag per token, then repairs the IOB sequence. Repair is required because the classifier chooses each token on its own and can emit I-object when the previous tag is O or a different type.",
    )
    pseudo(
        doc,
        """Algorithm P7  TrainEntityTagger(train_tokens, train_labels)
1. For every sentence and every token index i:
       feats ← TokenFeatures(tokens, i)          # algorithm P5
2. Count how often each "key=value" string appears
3. Drop a feature if its key is not in
       {bias, sh, digit, hyphen, cap, s2, s3, p2}
       and its count is below 2
4. X ← DictVectorizer(remaining dictionaries) as a sparse matrix
5. y ← the IOB label of every token, in the same order
6. clf ← LogisticRegressionTrain(X, y)          # algorithm P6
7. Return clf and the vectoriser

Algorithm P7-Predict  PredictEntities(clf, vectoriser, token_rows)
1. Build the same feature dictionaries, keeping only known features
2. pred ← clf.predict(X)
3. Split pred back into one list per sentence
4. For each sentence, RepairIOB(pred_tags)
5. Return the repaired tag lists

Algorithm RepairIOB(labels)
1. prev ← "O"
2. For each label lab:
       if lab starts with "I-":
           type ← the part after "I-"
           if prev is "B-"+type or "I-"+type:
               keep lab
           else:
               rewrite lab as "B-"+type
       else:
           keep lab
       prev ← the tag just written
3. Return the rewritten list""",
        "Pseudocode P7",
    )
    source_block(
        doc,
        PREV / "spans.py",
        40,
        53,
        "Python RepairIOB — accord_new/safebuild/spans.py, lines 40–53",
    )
    source_block(
        doc,
        PREV / "spans.py",
        12,
        37,
        "Python span reader used after tagging — accord_new/safebuild/spans.py, lines 12–37. A span is (start, end, type) with end exclusive.",
    )

    h(doc, "4.8  Previous algorithm P8 — mark an entity pair", 2)
    meta_line(doc, "Status", "Previous. The markup rule is kept. The classifier that reads the markup was replaced.")
    meta_line(doc, "Paper step", "Relation rows use <e1> ... </e1> and <e2> ... </e2>. e1 is the earlier span.")
    meta_line(doc, "Source", r"accord_new\safebuild\features.py, functions tag_entity_pair, parse_tagged_pair, relation_document")
    body(
        doc,
        "After entities are known, every ordered pair of spans becomes one relation instance. The earlier span is wrapped in e1 and the later span in e2. The relation classifier does not see the raw sentence. It sees a short document built from the two entity strings, the words between them, the last four words before e1, and the first four words after e2.",
    )
    pseudo(
        doc,
        """Algorithm P8  TagEntityPair(tokens, span_a, span_b)
1. first ← the span with the smaller start index
   second ← the other span
2. Walk the tokens. Insert <e1> before first and </e1> after it.
   Insert <e2> before second and </e2> after it.
3. Return the tokens joined by spaces

Algorithm P8-Document  RelationDocument(tagged_sentence)
1. e1 ← text inside <e1>...</e1>
   e2 ← text inside <e2>...</e2>
2. plain ← tagged sentence with the four tags removed
3. left ← words before e1
   mid ← words between e1 and e2
   right ← words after e2
4. Return the string
   "E1 {e1} MID {mid} E2 {e2} PRE {last 4 of left} POST {first 4 of right}" """,
        "Pseudocode P8",
    )
    source_block(
        doc,
        PREV / "features.py",
        59,
        121,
        "Python P8 — accord_new/safebuild/features.py, lines 59–121",
    )

    h(doc, "4.9  Previous algorithm P9 — relation classification", 2)
    meta_line(doc, "Status", "Previous. Modified in section 6.2.")
    meta_line(doc, "Input", "Official relations/train.csv column tagged_sentence and column relation_type.")
    meta_line(doc, "Output", "One of the ten relation labels, including none.")
    meta_line(doc, "Source", r"accord_new\safebuild\modeling.py, function train_relations, and features.relation_document")
    body(
        doc,
        "Each training row is turned into the document from algorithm P8. A TF-IDF vectoriser keeps word unigrams and bigrams, ignores tokens shorter than two characters, requires a term in at least two rows, keeps at most 4,000 terms, and uses sublinear term frequency (1 + log count). Logistic regression (algorithm P6) is then fit on those vectors. At prediction time the same vectoriser transforms the test documents.",
    )
    pseudo(
        doc,
        """Algorithm P9  TrainRelationClassifier(tagged_rows, labels)
1. documents ← RelationDocument(row) for each training row   # P8
2. X ← TF-IDF(documents) with
       lowercase = true
       n-gram range = 1 to 2
       min_df = 2
       max_features = 4000
       sublinear_tf = true
       token pattern = words of length at least 2
3. clf ← LogisticRegressionTrain(X, labels)                 # P6
4. Return clf and the vectoriser

Algorithm P9-Predict
1. documents ← RelationDocument(row) for each test row
2. X ← the same TF-IDF vectoriser, transform only
3. Return clf.predict(X)""",
        "Pseudocode P9",
    )

    h(doc, "4.10  Previous algorithm P10 — write the rule", 2)
    meta_line(doc, "Status", "Previous. Kept as the writer. A validator was added after it (section 7.4).")
    meta_line(doc, "Paper step", "Entities and relations together are the machine-readable form of the sentence.")
    meta_line(doc, "Source", r"accord_new\safebuild\rules.py, function compile_rule")
    body(
        doc,
        "IOB tags become entity nodes. Each node stores an id, the surface text, the type, and the token span. Every relation whose type is not none becomes an edge and one logical atom. The predicate is the CODE-ACCORD relation name. The two arguments are the head entity and the tail entity. This module does not invent a second tag set.",
    )
    pseudo(
        doc,
        """Algorithm P10  CompileRule(sentence, tokens, labels, relations)
1. spans ← read (start, end, type) from the IOB labels
2. nodes ← one node per span:
       id = e1, e2, e3, ... in order
       text = tokens[start:end] joined by spaces
       type, start, end
3. edges ← empty; logic ← empty
4. For each relation whose type is not "none":
       find the node ids of the head span and the tail span
       append an edge (type, source, target, texts, score)
       append a logical atom
           predicate(arg1 text and type, arg2 text and type)
5. Return sentence, nodes, edges, and logical_form""",
        "Pseudocode P10",
    )
    source_block(
        doc,
        PREV / "rules.py",
        1,
        75,
        "Python P10 — accord_new/safebuild/rules.py, lines 1–75",
    )

    h(doc, "4.11  Previous baseline algorithms", 2)
    body(
        doc,
        "The first experiment also scores two simple baselines. They are not the system that the website uses. They show what a memorised word list and a hand-written cue list can do on the same test file.",
    )
    body(
        doc,
        "Gazetteer entity baseline. On the training file, count the IOB tag of each lower-case word. At test time, tag each word with its most common training tag, or O if the word was never seen, then repair IOB.",
        space_after=4,
    )
    body(
        doc,
        "Keyword relation baseline. Look at the words between the two entities and inside the second entity. Test the cues in a fixed order that was set before looking at the test file: not-part-of, greater-equal, less-equal, greater, less, equal, part-of, necessity, selection, otherwise none.",
    )
    pseudo(
        doc,
        """Algorithm Baseline-NER  Gazetteer(train_tokens, train_labels, test_tokens)
1. For every training token, count its IOB label under the lower-case word
2. table[word] ← the label with the highest count
3. For each test sentence:
       tags ← table[lowercase(token)] or "O"
       RepairIOB(tags)

Algorithm Baseline-RE  KeywordRelation(tagged_sentence)
Look at (words between the entities) plus (entity 2), in this order:
1. "not part of"                         → not-part-of
2. "at least", "no less than", "or more" → greater-equal
3. "at most", "no more than", "or less"  → less-equal
4. "greater than", "more than", "exceed" → greater
5. "less than", "lower than"            → less
6. "equal"                               → equal
7. the middle is only "of" / "of the"   → part-of
8. must, shall, should, required, need  → necessity
9. located, such as, when, where, with,
   for, in, on, or an empty middle      → selection
10. otherwise                            → none""",
        "Pseudocode of the two previous baselines",
    )
    source_block(
        doc,
        PREV / "features.py",
        123,
        168,
        "Python keyword relation baseline — accord_new/safebuild/features.py, lines 123–168",
    )
    source_block(
        doc,
        PREV / "modeling.py",
        202,
        224,
        "Python gazetteer baseline — accord_new/safebuild/modeling.py, lines 202–224",
    )

    h(doc, "4.12  Previous pipeline, end to end", 2)
    pseudo(
        doc,
        """Algorithm PreviousPipeline(raw_text)     # first SafeBuild Standards system
1. cleaned ← CleanRegulatoryText(raw_text)                 # P1
2. For each sentence from NLTK sent_tokenize(cleaned):     # P2
3.     tokens ← NLTK word_tokenize(sentence)
4.     filter ← KeywordFilter(sentence)                   # P3
5.     contained ← SelfContained(sentence)                # P4
6.     iob ← PredictEntities(ner_clf, tokens)             # P5 + P6 + P7
7.     spans ← spans from iob
8.     relations ← empty
9.     For every pair of spans:
10.        tagged ← TagEntityPair(tokens, span_a, span_b) # P8
11.        label, score ← RelationClassifier(tagged)      # P9
12.        append the pair, the label, and the score
13.    rule ← CompileRule(sentence, tokens, iob, relations)  # P10
14. Return filter, contained, entities, relations, and rule

Training, once, before any user sentence:
    ner_clf ← TrainEntityTagger(entities/train.csv)
    rel_clf ← TrainRelationClassifier(relations/train.csv)
    entities/test.csv and relations/test.csv are never used for fitting.""",
        "Pseudocode — full previous pipeline",
    )

    # =====================================================================
    h(doc, "5. What was asked to change", 1)
    body(
        doc,
        "After the first system was in place, four changes were requested for the same CODE-ACCORD implementation: the same sentences, the same entity types, the same relation names, and the same official train and test files. The test file stays untouched in every round.",
    )
    numbered(
        doc,
        [
            "Replace logistic-regression entity recognition with a pretrained transformer, a sequence encoder, and a CRF. The running system is BERT word embeddings, a bidirectional LSTM, and a linear-chain CRF decoded by Viterbi.",
            "Replace TF-IDF logistic-regression relation classification with a BERT representation of the two entities and the text between them, trained with class-weighted focal loss so rare relations are not drowned by frequent ones.",
            "Add confidence-aware active learning. High confidence is at least 0.85. Low confidence is below 0.60. The loop asks for the uncertain, low-confidence, and rare-class rows instead of training once on every training row.",
            "Add a hybrid check after the rule is written. Six symbolic tests accept or reject the rule. The machine-learning models still propose the entities and the relation. The checks do not replace them.",
        ],
    )
    body(
        doc,
        "The pretrained encoder used by the running code is google/bert_uncased_L-4_H-512_A-8 (4 layers, hidden size 512, 8 attention heads), with the bert-base-uncased WordPiece vocabulary. Embeddings are computed with the encoder in evaluation mode and then cached. The BiLSTM-CRF head and the relation MLP are the parts that are trained. That is the algorithm in the source, and it is the algorithm written below.",
    )

    # =====================================================================
    h(doc, "6. Modified algorithms", 1)
    body(
        doc,
        "A modified algorithm does the same job as a previous algorithm, on the same files, with a different method. Each section below names the previous algorithm it replaces, then gives the new method as pseudocode and as Python.",
    )

    h(doc, "6.1  Modified entity recognition  (replaces P5 + P6 + P7)", 2)
    meta_line(doc, "Status", "Modified.")
    meta_line(doc, "Previous flow", "Token features → logistic regression → one tag per token → IOB repair.")
    meta_line(doc, "Modified flow", "Word tokens → BERT WordPiece → mean-pool subwords back to words → BiLSTM → emission scores → linear-chain CRF → Viterbi path → IOB repair.")
    meta_line(doc, "Source", r"accord_update\safebuild_new\bert_ner.py and crf.py")
    body(
        doc,
        "The label set does not change. The output is still IOB over object, property, quality, and value. What changes is that the tag of a token can depend on the tags of the other tokens. Logistic regression could not do that. The CRF can, because its score includes a transition from the previous tag to the current tag, and Viterbi searches the whole path.",
    )
    body(doc, "Step A. Contextual word vectors.", bold=True, space_after=4)
    body(
        doc,
        "The sentence is already split into the corpus word tokens. BERT's WordPiece tokeniser may split one word into several pieces. The encoder returns one vector per piece, of length H = 512. Those piece vectors are averaged back onto the original word, so the BiLSTM still sees one vector per corpus token. Special tokens with no word id are ignored. If a word received no pieces, its vector stays zero.",
    )
    body(doc, "Step B. BiLSTM and emissions.", bold=True, space_after=4)
    body(
        doc,
        "Each word vector is layer-normalised and dropped out (dropout probability 0.2). A one-layer bidirectional LSTM with hidden size 128 in each direction produces a 256-dimensional state. That state is layer-normalised, dropped out, and projected by a linear layer to 9 scores, one per IOB tag: O and the B- and I- forms of the four entity types. These scores are the CRF emissions.",
    )
    body(doc, "Step C. Train the CRF, then decode.", bold=True, space_after=4)
    body(
        doc,
        "Training minimises the mean negative log-likelihood of the gold tag path. Decoding runs Viterbi and also returns a length-normalised sequence confidence. The decoded tags still pass through the same IOB repair as the previous system. The CRF layer itself is new, so its equations are written in full in section 7.1. The training loop that chooses which sentences to show the model is the new active-learning algorithm in section 7.3.",
    )
    pseudo(
        doc,
        """Algorithm M1  BertWordVectors(token_rows)
Input: sentences already split into corpus word tokens
Output: for each sentence, a matrix of shape (number of words, 512)

1. Load pretrained BERT google/bert_uncased_L-4_H-512_A-8
   and the bert-base-uncased WordPiece tokeniser
2. Put BERT in evaluation mode. Do not update BERT weights.
3. For each batch of sentences:
       Encode with is_split_into_words = true,
       truncation, max length 96, padding
       hidden ← BERT last hidden state          # (batch, subwords, 512)
       For each sentence in the batch:
           word_matrix ← zeros (n_words, 512)
           counts ← zeros (n_words)
           For each subword position t with word id w:
               if w is a real word index:
                   word_matrix[w] ← word_matrix[w] + hidden[t]
                   counts[w] ← counts[w] + 1
           For each word with counts[w] > 0:
               word_matrix[w] ← word_matrix[w] / counts[w]
4. Return the word matrices. Cache them on disk.

Algorithm M1-Head  BiLSTMCRFForward(word_matrix, gold_tags or none)
1. x ← Dropout(LayerNorm(word_matrix))
2. h ← BiLSTM(x)                    # 1 layer, 128 units each direction
3. emissions ← Linear(Dropout(LayerNorm(h)))     # 9 IOB scores per word
4. If gold tags are given:
       return CRF negative log-likelihood(emissions, gold tags)
   Else:
       path, confidence ← Viterbi(emissions)     # section 7.1
       also compute the mean token entropy of the softmax emissions
       return path, confidence, entropy

Algorithm M1-Train  TrainNERHead(word_matrices, gold_IOB, epochs)
Optimiser: AdamW, learning rate 0.003 in the running script,
           weight decay 0.01, gradient clip 1.0, batch size 16
1. For each epoch:
       shuffle sentences
       loss ← BiLSTMCRFForward(batch, gold tags)
       back-propagate only through the BiLSTM-CRF head
2. Predict:
       labels ← RepairIOB(IOB names of the Viterbi path)
       return labels, sequence confidence, mean entropy""",
        "Pseudocode M1 — modified entity recognition",
    )
    source_block(
        doc,
        NEW / "bert_ner.py",
        36,
        128,
        "Python M1 model and BERT pooling — accord_update/safebuild_new/bert_ner.py, lines 36–128",
    )
    source_block(
        doc,
        NEW / "bert_ner.py",
        167,
        227,
        "Python M1 training and prediction — accord_update/safebuild_new/bert_ner.py, lines 167–227",
    )

    h(doc, "6.2  Modified relation classification  (replaces P9)", 2)
    meta_line(doc, "Status", "Modified.")
    meta_line(doc, "Previous flow", "Hand-built context string → TF-IDF unigrams and bigrams → logistic regression.")
    meta_line(doc, "Modified flow", "Strip <e1> and <e2> but remember where the two entities sit → BERT on the plain sentence → pool [CLS], entity 1, entity 2, and the tokens between them → residual MLP → 10-way softmax, trained with class-weighted focal loss.")
    meta_line(doc, "Source", r"accord_update\safebuild_new\bert_re.py")
    body(
        doc,
        "The ten labels do not change, and the pair is still marked with <e1> and <e2> exactly as in the paper. The classifier no longer sees a bag of character n-grams. It sees four BERT vectors concatenated into one vector of length 4 times 512 = 2,048.",
    )
    bullets(
        doc,
        [
            "h_CLS is the first BERT position. It is a summary of the sentence.",
            "h_E1 is the mean of the BERT positions whose character offsets overlap entity 1.",
            "h_E2 is the mean of the positions that overlap entity 2.",
            "h_MID is the mean of the positions that sit strictly between the two entities. If that span is empty, h_MID is the average of h_E1 and h_E2.",
            "If an entity has no overlapping piece, that slot falls back to h_CLS.",
        ],
    )
    body(
        doc,
        "Many relation rows share one sentence, because one sentence contains several entity pairs. The encoder runs once per distinct sentence and the four-vector features are gathered per pair. The head is a small MLP: LayerNorm, dropout, a linear map from 2,048 to 512, GELU, LayerNorm, dropout, and a linear map to 10 logits. Training uses class-weighted focal loss (section 7.2) instead of ordinary cross-entropy, with gamma = 2. The running script uses AdamW with learning rate 0.0015, weight decay 0.01, and gradient clip 1.0.",
    )
    pseudo(
        doc,
        """Algorithm M2  RelationFeatures(tagged_sentences)
1. For each tagged sentence:
       e1, e2 ← text inside the tags
       plain ← sentence with the tags removed and spaces collapsed
       record the character start and end of e1 and of e2 in plain
2. Group pairs that share the same plain sentence
3. For each unique plain sentence, run pretrained BERT
   (evaluation mode, max length 96) and keep the last hidden state
   and the character offsets of each WordPiece
4. For each pair:
       h_CLS ← hidden state at position 0
       h_E1 ← mean of states whose offsets overlap entity 1, else h_CLS
       h_E2 ← mean of states whose offsets overlap entity 2, else h_CLS
       h_MID ← mean of states lying strictly between the entities,
                else (h_E1 + h_E2) / 2
       feature ← concatenate(h_CLS, h_E1, h_E2, h_MID)     # length 2048
5. Return one feature row per relation instance

Algorithm M2-Head  RelationMLP(feature)
1. x ← Dropout(LayerNorm(feature))
2. x ← GELU(Linear_2048_to_512(x))
3. logits ← Linear_512_to_10(Dropout(LayerNorm(x)))
4. Return logits over the ten CODE-ACCORD relation labels

Algorithm M2-Train
Loss ← ClassWeightedFocalLoss(logits, gold label)    # section 7.2
Predict:
    probability ← softmax(logits)
    label ← class with the largest probability
    confidence ← that probability
    entropy ← normalised entropy of the ten probabilities""",
        "Pseudocode M2 — modified relation classification",
    )
    source_block(
        doc,
        NEW / "bert_re.py",
        40,
        144,
        "Python M2 pair markup and BERT span pooling — accord_update/safebuild_new/bert_re.py, lines 40–144",
    )
    source_block(
        doc,
        NEW / "bert_re.py",
        179,
        253,
        "Python M2 head, training, and prediction — accord_update/safebuild_new/bert_re.py, lines 179–253",
    )

    h(doc, "6.3  What was not modified", 2)
    body(
        doc,
        "These previous algorithms still run, with the same keyword lists and the same span rules.",
    )
    bullets(
        doc,
        [
            "P1 text cleanup, P2 NLTK sentence and word tokenisation, P3 keyword filter, P4 self-contained decision.",
            "The IOB inventory and the span reader (start, end, type). RepairIOB still runs on the CRF output.",
            "P8 still places <e1> on the earlier span and <e2> on the later span before relation classification.",
            "P10 still writes the entity nodes, the edges, and the logical form. The new validator runs after that writer.",
            "The official test CSV files are still held out. They are not added to the active-learning pool.",
        ],
    )

    # =====================================================================
    h(doc, "7. Newly added algorithms", 1)
    body(
        doc,
        "These four algorithms are not replacements of a paper procedure. The first system did not contain them. The modified taggers call the first two. Active learning decides which training rows the modified taggers see. The validator runs after the previous rule writer.",
    )

    h(doc, "7.1  New algorithm N1 — linear-chain conditional random field", 2)
    meta_line(doc, "Status", "Newly added. Used inside modified entity recognition (M1).")
    meta_line(doc, "Source", r"accord_update\safebuild_new\crf.py, class LinearChainCRF")
    body(
        doc,
        "A linear-chain CRF scores a whole tag path, not one tag at a time. It has three learned parameter groups, each started from a uniform draw between -0.1 and 0.1: a start score for every tag, an end score for every tag, and a transition score from every tag to every tag. The BiLSTM supplies the emission score of each tag at each position.",
    )
    body(
        doc,
        "Let y1 ... yL be a tag path and e_t(y) the emission of tag y at position t. The path score is",
    )
    pseudo(
        doc,
        """score(x, y) = start[y1]
             + emission_1[y1]
             + sum over t = 2..L of ( transition[y(t-1), y(t)] + emission_t[y(t)] )
             + end[yL]

The normaliser log Z(x) is the log of the sum of exp(score) over every possible
path. It is computed by the forward algorithm, which at each position replaces
the sum over previous tags by logsumexp. Positions past the true sentence
length are masked, so padding tokens do not change the score.

Training loss for one sentence, averaged over the batch:
    NLL = log Z(x) - score(x, y_gold)

Decoding uses Viterbi. At each position it keeps only the best previous tag
instead of logsumexp. The best path y* is recovered by walking the stored
previous-tag pointers backward from the best final tag.

Sequence confidence, a number in (0, 1]:
    confidence = exp( (score(x, y*) - log Z(x)) / L )
where L is the number of real tokens. Dividing by L stops long sentences from
looking artificially uncertain.""",
        "Equations N1",
    )
    pseudo(
        doc,
        """Algorithm N1-Partition  LogZ(emissions, mask)
# emissions has shape (batch, time, 9 tags)
1. score ← start_transitions + emissions[:, 0]
2. For t = 1 .. last position:
       next ← score[:, previous_tag] + transition[previous, current]
              + emissions[:, t, current]
       next ← logsumexp over previous_tag
       if mask[:, t] is false, keep the old score (padding)
       else score ← next
3. score ← score + end_transitions
4. Return logsumexp over the tag at the last position

Algorithm N1-Gold  GoldScore(emissions, gold_tags, mask)
1. score ← start[y1] + emission_1[y1]
2. For each later position t that is inside the mask:
       score ← score + transition[y(t-1), y(t)] + emission_t[y(t)]
3. score ← score + end[last real tag]
4. Return score

Algorithm N1-Loss
1. Return the batch mean of (LogZ - GoldScore)

Algorithm N1-Viterbi  Decode(emissions, mask)
1. score ← start + emissions[:, 0]
2. For each later position t:
       best_score, best_prev ← max over previous tag of
           score[previous] + transition[previous, current]
       best_score ← best_score + emissions[:, t]
       store best_prev
       if this position is padding, keep the old score
3. score ← score + end
4. last tag ← argmax score
5. Walk best_prev backward to build the path, then reverse it
6. confidence ← exp( (best score - LogZ) / length )
7. Return the path and the confidence""",
        "Pseudocode N1",
    )
    source_block(
        doc,
        NEW / "crf.py",
        1,
        105,
        "Python N1 — accord_update/safebuild_new/crf.py, lines 1–105 (the whole CRF layer)",
    )

    h(doc, "7.2  New algorithm N2 — class-weighted focal loss", 2)
    meta_line(doc, "Status", "Newly added. Used to train modified relation classification (M2).")
    meta_line(doc, "Source", r"accord_update\safebuild_new\bert_re.py, class ClassWeightedFocalLoss and function compute_class_weights")
    body(
        doc,
        "The relation file is unbalanced. selection and none are common. less, not-part-of, and several comparison labels are rare. Ordinary cross-entropy spends most of its gradient on the common classes. Focal loss down-weights an example the model is already sure about, and a class weight lifts the rare classes.",
    )
    pseudo(
        doc,
        """Algorithm N2  ClassWeights(training_labels)
There are C = 10 relation classes. N = number of training labels in this fit.
For each class t, with count c_t (at least 1):
    raw_t = min( sqrt( N / (C * c_t) ) , 5.0 )
Then divide every raw weight by the mean raw weight,
so the weights average to 1.

Algorithm N2-Loss  FocalLoss(logits, gold class t)
gamma = 2.0
1. p ← softmax(logits)
2. p_t ← probability of the gold class
3. alpha_t ← class weight of the gold class
4. loss = - alpha_t * (1 - p_t)^gamma * log(p_t)
5. Return the mean loss over the batch

When p_t is already close to 1, (1 - p_t)^gamma is close to 0,
so that easy example contributes little.
When p_t is small, the factor stays near 1 and the class weight
alpha_t still emphasises a rare gold class.""",
        "Pseudocode N2",
    )
    source_block(
        doc,
        NEW / "bert_re.py",
        147,
        176,
        "Python N2 — accord_update/safebuild_new/bert_re.py, lines 147–176",
    )

    h(doc, "7.3  New algorithm N3 — confidence-aware active learning", 2)
    meta_line(doc, "Status", "Newly added. It wraps M1 and M2. It does not change their equations.")
    meta_line(doc, "Source", r"accord_update\safebuild_new\active_learning.py and the training loop in run_paltf.py")
    body(
        doc,
        "The first system fit once on every row of the official training file. The new loop holds the official test file out, cuts a validation slice from the training file, starts from a seed subset, and then asks for the rows the current model is least sure about. Those rows stand in for an expert annotation. Their gold labels already exist in the corpus, so the experiment can measure the loop without a new human labelling campaign. The test file is scored after each round and is never moved into the training pool.",
    )
    body(doc, "Split of the official training file, seed 42.", bold=True, space_after=4)
    bullets(
        doc,
        [
            "Shuffle the training indices.",
            "Validation = the first 15 percent. It is used only to measure validation F1. It is not a query target.",
            "Of the remaining 85 percent, the seed training set is the first 45 percent.",
            "The other 55 percent of that remainder is the unlabelled pool U.",
        ],
    )
    body(doc, "Confidence bands. These thresholds were set for the experiment.", bold=True, space_after=4)
    table(
        doc,
        ["Band", "Rule", "Intended action"],
        [
            ["High", "confidence ≥ 0.85", "Candidate for review and assisted acceptance"],
            ["Medium", "0.60 ≤ confidence < 0.85", "Expert verification"],
            ["Low", "confidence < 0.60", "Priority for expert annotation"],
        ],
        col_widths=[1.3, 2.4, 3.0],
    )
    body(
        doc,
        "The acquisition score is higher when the row should be queried next. For relations, a rare predicted label adds 0.25. A confidence below 0.60 adds 0.20. Rare relation names in this bonus are less, not-part-of, greater, less-equal, equal, and greater-equal. Entity-recognition queries use the same formula, but they do not pass a predicted label, so the rare-class bonus applies only to relations.",
    )
    pseudo(
        doc,
        """Algorithm N3  ConfidenceCategory(confidence)
T_high = 0.85
T_low  = 0.60
1. If confidence ≥ 0.85: return High
2. If confidence ≥ 0.60: return Medium
3. Otherwise: return Low

Algorithm N3-Score  AcquisitionScore(confidence, entropy, predicted_label)
1. least_conf ← 1 - clamp(confidence, 0, 1)
2. rare_bonus ← 0.25 if predicted_label is a rare relation, else 0
3. low_bonus ← 0.20 if confidence < 0.60, else 0
4. Return 0.50 * least_conf + 0.50 * entropy + rare_bonus + low_bonus

Algorithm N3-Select  SelectTopK(pool, k)
1. Score every row still in the pool
2. Sort by score, largest first
3. Return the first k indices
   Entity recognition uses k = 100
   Relation classification uses k = 500

Algorithm N3-Loop  ActiveTrain(task)     # task is NER or relations
1. Split official train.csv into validation, seed, and pool U
   as described above. Do not touch test.csv.
2. Train the modified model on the seed.
   NER: 6 epochs, AdamW learning rate 0.003, batch 16
   Relations: 14 epochs, AdamW learning rate 0.0015
3. For round = 0, 1, 2, 3:
       measure validation F1 and test F1
       if round < 3 and the pool is not empty:
           score the pool
           selected ← SelectTopK(pool, k)
           move selected rows from the pool into the training set
           train further on the enlarged training set
           NER: 4 more epochs
           Relations: 8 more epochs
4. The model after round 3 is the model that is saved and served.
   Round 3 measures the final pool. It does not query again.""",
        "Pseudocode N3",
    )
    source_block(
        doc,
        NEW / "active_learning.py",
        1,
        102,
        "Python N3 scoring and selection — accord_update/safebuild_new/active_learning.py, lines 1–102",
    )
    source_block(
        doc,
        ROOT / "accord_update" / "run_paltf.py",
        185,
        286,
        "Python N3 entity-recognition loop as executed — accord_update/run_paltf.py, lines 185–286",
    )
    source_block(
        doc,
        ROOT / "accord_update" / "run_paltf.py",
        323,
        381,
        "Python N3 relation loop as executed — accord_update/run_paltf.py, lines 323–381",
    )

    h(doc, "7.4  New algorithm N4 — six-check rule validator", 2)
    meta_line(doc, "Status", "Newly added. It runs after previous algorithm P10. It does not retag the sentence.")
    meta_line(doc, "Source", r"accord_update\safebuild_new\rule_validator.py, function validate_rules")
    body(
        doc,
        "The models propose entities and relations. This algorithm then accepts or rejects each proposed rule. A rule is valid only when all six checks pass. Relations labelled none are skipped, as they were in the previous writer. The canonical string of a rule is predicate(slug of argument 1, argument 2).",
    )
    table(
        doc,
        ["Check", "Name", "Passes when"],
        [
            ["1", "argument_existence", "Both arguments are non-empty, and both node ids exist among the extracted entities when ids are present."],
            ["2", "type_compatibility", "The pair of entity types is in the allowed set for that relation. Comparison relations must involve a value. part-of links objects and properties. necessity and selection allow the pairs listed in the source."],
            ["3", "numerical_units", "If an argument is a value, or contains a number or a number-word, it must also contain a recognised unit (mm, m, percent, minutes, EI class, and the other units in the source pattern)."],
            ["4", "comparison_operands", "For greater, greater-equal, equal, less-equal, and less: one side is a value or contains a number, and the other side is an object, property, or quality. Other relations pass this check automatically."],
            ["5", "contradiction_free", "Inside one sentence, a lower bound that is above an upper bound on the same argument fails. part-of and not-part-of on the same pair also fail."],
            ["6", "source_traceability", "The sentence is non-empty, and both argument strings occur in that sentence."],
        ],
        col_widths=[0.7, 1.7, 4.3],
    )
    pseudo(
        doc,
        """Algorithm N4  ValidateRules(sentence, entities, relations)
1. validated ← empty list
   bounds ← map from argument slug to a list of (predicate, number)
   parts ← map from (arg1 slug, arg2 slug) to a set of part predicates

2. For each relation whose type is not "none":
       c1 ← both argument texts are non-empty
            (and both ids exist in the entity list, if ids were supplied)
       c2 ← (type of arg1, type of arg2) is allowed for this predicate
       c3 ← true
       For each argument that is type "value" or contains a number:
           if it has no unit, c3 ← false
       If the predicate is a comparison:
           c4 ← one side is a value or a number
                AND the other side is object, property, or quality
       Else:
           c4 ← true
       c6 ← sentence is non-empty
            AND both argument texts occur in the sentence
       c5 ← true for now
       Store the rule with these six checks
       If it is a comparison and arg2 contains a number:
           record (predicate, number) under the slug of arg1
       If it is part-of or not-part-of:
           record the predicate under the pair of slugs

3. Contradiction pass (check 5), across the rules of this sentence:
       If some argument has a greater / greater-equal number
          and a less / less-equal number
          and the largest lower bound is above the smallest upper bound:
              mark contradiction_free = false on those rules
       If the same pair has both part-of and not-part-of:
              mark contradiction_free = false on those rules

4. A rule is valid if and only if all six checks are true
5. Return the rules, the counts of valid and rejected rules,
   and pass_rate = valid / total (or 1 when there are no rules)""",
        "Pseudocode N4",
    )
    source_block(
        doc,
        NEW / "rule_validator.py",
        19,
        75,
        "Python N4 allowed type pairs and unit pattern — accord_update/safebuild_new/rule_validator.py, lines 19–75",
    )
    source_block(
        doc,
        NEW / "rule_validator.py",
        100,
        225,
        "Python N4 — accord_update/safebuild_new/rule_validator.py, lines 100–225",
    )

    # =====================================================================
    h(doc, "8. Modified pipeline, end to end", 1)
    body(
        doc,
        "This is the system in accord_update. Steps that still use a previous algorithm are marked with their P number.",
    )
    pseudo(
        doc,
        """Algorithm ModifiedPipeline(raw_text)      # SafeBuild New, PAL-TF
# Models were trained by ActiveTrain (N3) on the official training file.
# BERT weights stay at their pretrained values.

1. cleaned ← CleanRegulatoryText(raw_text)                  # P1, unchanged
2. For each sentence from NLTK sent_tokenize(cleaned):      # P2, unchanged
3.     tokens ← NLTK word_tokenize(sentence)                # P2, unchanged
4.     filter ← KeywordFilter(sentence)                    # P3, unchanged
5.     contained ← SelfContained(sentence)                 # P4, unchanged
6.     word_vectors ← BertWordVectors(tokens)              # M1
7.     path, ner_confidence, ner_entropy ←
           Viterbi(BiLSTM(word_vectors))                   # M1 + N1
8.     iob ← RepairIOB(path)                               # previous repair
9.     spans ← (start, end, type) from iob
10.    ner_band ← ConfidenceCategory(ner_confidence)       # N3
11.    relations ← empty
12.    For every pair of spans:
13.        tagged ← TagEntityPair(tokens, span_a, span_b)  # P8, unchanged
14.        feature ← RelationFeatures(tagged)              # M2
15.        label, score, entropy ← RelationMLP(feature)    # M2, trained by N2
16.        band ← ConfidenceCategory(score)                # N3
17.        append the pair, the label, the score, and the band
18.    draft ← CompileRule(sentence, tokens, iob, relations)  # P10, unchanged
19.    checked ← ValidateRules(sentence, draft.entities,
                               draft.relations)            # N4, new
20.    Return filter, contained, entities, relations,
       confidence bands, logical form, and the six check results

Training is separate from this user-facing pipeline:
    ActiveTrain(entity recognition)     # N3 around M1 and N1
    ActiveTrain(relation classification) # N3 around M2 and N2
    test.csv is scored and never trained on.""",
        "Pseudocode — full modified pipeline",
    )

    h(doc, "9. One sentence through both algorithms", 1)
    body(
        doc,
        "The walk-through below shows the data flow. The entity types and the relation name in the illustration are a schematic of the label scheme. They are not a claim about a particular row of the test file.",
    )
    body(doc, "Illustration sentence: \"The fire door must be self-closing.\"", bold=True)
    table(
        doc,
        ["Step", "Previous algorithm", "Modified algorithm"],
        [
            [
                "Cleanup and tokens",
                "P1–P2. Tokens: The, fire, door, must, be, self-closing, .",
                "Same tokens. P1 and P2 are unchanged.",
            ],
            [
                "Filter",
                "P3. Deontic hit on must. The sentence passes.",
                "Same filter result.",
            ],
            [
                "Self-contained",
                "P4. No external section and no unresolved this/these. Label complete-regulatory.",
                "Same decision.",
            ],
            [
                "Entities",
                "P5–P7. Each token gets local features. Logistic regression emits an IOB tag. RepairIOB fixes illegal I- tags. Spans are read from the tags.",
                "M1 + N1. BERT averages WordPieces into one 512-d vector per token. BiLSTM makes emissions. Viterbi picks one legal-scoring path. RepairIOB still runs. A sequence confidence is stored.",
            ],
            [
                "Pair markup",
                "P8. Earlier span in <e1>, later span in <e2>.",
                "Same markup.",
            ],
            [
                "Relation",
                "P9. The string E1 … MID … E2 … PRE … POST is turned into TF-IDF and classified by logistic regression. The score is a softmax probability.",
                "M2 + N2. BERT pools [CLS], entity 1, entity 2, and the words between them. The MLP, trained with focal loss, returns one of the ten labels and a probability.",
            ],
            [
                "Confidence band",
                "Not computed. Only the class probability is stored.",
                "N3. At least 0.85 is High, 0.60 to 0.85 is Medium, below 0.60 is Low.",
            ],
            [
                "Rule",
                "P10. Drop none. Write necessity-style logical atom using the predicted predicate and the two arguments.",
                "P10 writes the same kind of atom. N4 then runs the six checks and marks the rule valid or rejected.",
            ],
        ],
        col_widths=[1.3, 2.7, 2.7],
    )

    h(doc, "10. Parameters, in one place", 1)
    body(doc, "Previous model parameters. These are implementation choices. The paper does not publish them.", bold=True, space_after=4)
    table(
        doc,
        ["Parameter", "Value", "Where it is used"],
        [
            ["Random seed", "42", "Logistic regression"],
            ["Logistic C", "1.0, so penalty alpha = 1", "Entity tagger and relation classifier"],
            ["Class weight", "balanced", "Both logistic models"],
            ["Solver", "saga", "Both logistic models"],
            ["Max iterations / tolerance", "300 / 0.001", "Both logistic models"],
            ["NER rare-feature cutoff", "2 occurrences", "Word features only. Shape and affix features are always kept."],
            ["TF-IDF", "unigrams and bigrams, min_df 2, at most 4000 terms, sublinear tf", "Relation classifier"],
            ["Bootstrap rounds", "1000", "Score intervals in the experiment"],
        ],
        col_widths=[2.0, 2.4, 2.3],
    )
    body(doc, "Modified and new parameters, as the running script actually trains.", bold=True, space_after=4)
    table(
        doc,
        ["Parameter", "Value", "Where it is used"],
        [
            ["BERT encoder", "google/bert_uncased_L-4_H-512_A-8", "M1 and M2, evaluation mode, weights not updated"],
            ["WordPiece vocabulary", "bert-base-uncased", "Tokenisation into subwords"],
            ["Maximum length", "96", "NER and relation encoding"],
            ["BiLSTM", "1 layer, 128 units each direction", "M1"],
            ["Dropout", "0.2", "M1 and M2"],
            ["NER head optimiser", "AdamW, learning rate 0.003, weight decay 0.01, clip 1.0, batch 16", "M1 inside N3"],
            ["NER epochs", "6 on the seed, then 4 after each query round", "run_paltf.py"],
            ["Relation head", "MLP 2048 → 512 → 10, GELU", "M2"],
            ["Focal loss gamma", "2.0", "N2"],
            ["Class-weight cap", "5.0, then divide by the mean", "N2"],
            ["Relation optimiser", "AdamW, learning rate 0.0015, weight decay 0.01, clip 1.0", "M2 inside N3"],
            ["Relation epochs", "14 on the seed, then 8 after each query round", "run_paltf.py"],
            ["Active-learning split", "15 percent validation, then 45 percent of the rest as the seed", "N3"],
            ["Query rounds", "3, then a final measurement round that does not query", "N3"],
            ["Rows queried per round", "100 entity sentences, 500 relation rows", "N3"],
            ["High / low thresholds", "0.85 and 0.60", "N3"],
            ["Acquisition weights", "0.50 least-confidence + 0.50 entropy + 0.25 rare + 0.20 low", "N3"],
            ["Random seed", "42", "The shuffle that builds validation, seed, and pool"],
        ],
        col_widths=[1.8, 3.0, 1.9],
    )

    h(doc, "11. Where each algorithm lives", 1)
    table(
        doc,
        ["ID", "Algorithm", "File"],
        [
            ["P1", "Clean regulation text", r"accord_new\safebuild\preprocess.py"],
            ["P2", "NLTK sentences and words", r"accord_new\safebuild\preprocess.py"],
            ["P3", "Keyword filter", r"accord_new\safebuild\preprocess.py"],
            ["P4", "Self-contained decision", r"accord_new\safebuild\preprocess.py"],
            ["P5", "Token features", r"accord_new\safebuild\features.py"],
            ["P6", "Logistic regression", r"accord_new\safebuild\modeling.py"],
            ["P7", "Entity recognition and IOB repair", r"accord_new\safebuild\modeling.py and spans.py"],
            ["P8", "<e1> <e2> markup and relation document", r"accord_new\safebuild\features.py"],
            ["P9", "TF-IDF relation classification", r"accord_new\safebuild\modeling.py"],
            ["P10", "Knowledge-graph rule", r"accord_new\safebuild\rules.py"],
            ["M1", "BERT + BiLSTM + CRF entity recognition", r"accord_update\safebuild_new\bert_ner.py"],
            ["M2", "BERT span-pooling relation classification", r"accord_update\safebuild_new\bert_re.py"],
            ["N1", "Linear-chain CRF", r"accord_update\safebuild_new\crf.py"],
            ["N2", "Class-weighted focal loss", r"accord_update\safebuild_new\bert_re.py"],
            ["N3", "Confidence-aware active learning", r"accord_update\safebuild_new\active_learning.py and run_paltf.py"],
            ["N4", "Six-check rule validator", r"accord_update\safebuild_new\rule_validator.py"],
        ],
        col_widths=[0.6, 3.2, 2.9],
    )
    body(
        doc,
        "The first system is trained by python run_experiment.py inside accord_new. The modified system is trained by python run_paltf.py inside accord_update. Both commands read the official CODE-ACCORD train.csv and test.csv files and do not refit on the test file.",
    )

    h(doc, "12. Short index", 1)
    bullets(
        doc,
        [
            "Previous, paper procedure: P1 cleanup, P2 tokenisation, P3 keyword filter, P4 self-contained check, P8 entity-pair markup, P10 rule writer, plus the shared label lists.",
            "Previous, first models on that procedure: P5 token features, P6 logistic regression, P7 entity tagger, P9 TF-IDF relation classifier. Two baselines sit beside them: a word gazetteer and a keyword relation list.",
            "Modified: M1 replaces P5–P7. M2 replaces P9.",
            "Newly added: N1 CRF, N2 focal loss, N3 active learning, N4 six-check validator.",
            "Unchanged inside the modified system: P1, P2, P3, P4, the IOB span rules, P8, and P10.",
        ],
    )

    core = doc.core_properties
    core.title = "CODE-ACCORD previous, modified, and newly added algorithms"
    core.subject = "SafeBuild Standards algorithm record for the CODE-ACCORD implementation"
    core.category = "Algorithms"

    OUT.parent.mkdir(parents=True, exist_ok=True)
    doc.save(OUT)
    print(f"Wrote {OUT}")


if __name__ == "__main__":
    build()
