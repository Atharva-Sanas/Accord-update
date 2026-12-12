"""Configuration for SafeBuild New (PAL-TF) on the CODE-ACCORD corpus."""

PAPER_TITLE = (
    "CODE-ACCORD: A Corpus of Building Regulatory Data for Rule Generation "
    "towards Automatic Compliance Checking"
)
PAPER_DOI = "10.1038/s41597-024-04320-x"
DATASET_URL = "https://github.com/Accord-Project/CODE-ACCORD/"

ENTITY_LABELS = ("object", "property", "quality", "value")
IOB_LABELS = (
    "O",
    "B-object",
    "I-object",
    "B-property",
    "I-property",
    "B-quality",
    "I-quality",
    "B-value",
    "I-value",
)
IOB_TO_ID = {lab: idx for idx, lab in enumerate(IOB_LABELS)}
ID_TO_IOB = {idx: lab for idx, lab in enumerate(IOB_LABELS)}

RELATION_LABELS = (
    "selection",
    "necessity",
    "part-of",
    "not-part-of",
    "greater",
    "greater-equal",
    "equal",
    "less-equal",
    "less",
    "none",
)
REL_TO_ID = {lab: idx for idx, lab in enumerate(RELATION_LABELS)}
ID_TO_REL = {idx: lab for idx, lab in enumerate(RELATION_LABELS)}

# Special entity marker tokens for Improvement 2 (BERT Relation Classification)
ENTITY_MARKERS = ("[E1]", "[/E1]", "[E2]", "[/E2]")

# CODE-ACCORD automatic filter keywords
QUANTITATIVE_KEYWORDS = (
    "less than",
    "greater than",
    "equal",
    "at least",
    "higher than",
    "more than",
    "lower than",
)
SUBJECTIVE_KEYWORDS = (
    "should be",
    "recommended",
    "preferred",
    "advisable",
)
DEONTIC_KEYWORDS = (
    "must",
    "shall",
    "could",
    "prohibit",
)

# Pretrained BERT backbone (Google Research BERT-Small: L=4, H=512, A=8)
# Chosen for full end-to-end fine-tuning on CPU while preserving BERT WordPiece
# tokenization and multi-head self-attention. Supports bert-base-uncased or
# nlpaueb/legal-bert-base-uncased as drop-in replacements.
DEFAULT_BERT_MODEL = "google/bert_uncased_L-4_H-512_A-8"
DEFAULT_TOKENIZER_NAME = "bert-base-uncased"

# PAL-TF Active Learning thresholds (proposed experimental thresholds)
T_HIGH = 0.85
T_LOW = 0.60

# Training hyperparameters
RANDOM_SEED = 42
MAX_SEQ_LEN_NER = 96
MAX_SEQ_LEN_RE = 96
BATCH_SIZE_NER = 16
BATCH_SIZE_RE = 32
LR_BERT = 8e-5
LR_HEAD = 1.5e-3
WEIGHT_DECAY = 0.01
DROPOUT = 0.2
LSTM_HIDDEN = 128
FOCAL_GAMMA = 2.0

# Active Learning schedule on the official train split (test.csv remains untouched)
VAL_RATIO = 0.15
INIT_SEED_RATIO = 0.45
AL_ROUNDS = 3
AL_K_NER = 100
AL_K_RE = 500
INIT_EPOCHS_NER = 4
AL_EPOCHS_NER = 2
INIT_EPOCHS_RE = 3
AL_EPOCHS_RE = 2

BOOTSTRAP_ROUNDS = 1000
ALPHA = 0.05
