"""
Configuration to Run the Model Family and Sub Family experiments
Model Family -> Feature Set Used
Model Sub Family -> Train-Test Data Split Stratergy Used
"""
from pathlib import Path
from itertools import product

PACKAGE_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = PACKAGE_DIR.parent.parent  # when package is placed under <project>/Modeling/
DATA_VERSION = "Data_Clustering"
DATA_DIR = PROJECT_ROOT / "data" / DATA_VERSION
RESULTS_DIR = PROJECT_ROOT / "Results" / "Modeling"
MASTER_FILE = DATA_DIR / "LLM_data_aggregate_all_participants.csv"
PREPROCESSED_FILE = DATA_DIR / "LLM_data_aggregate_all_participants_preprocessed.csv"
TARGET = "td_or_asd"
ID_COLUMN = "sub"
FSR_COLUMN = "FSR"
RANDOM_STATE = 42

NLP_FEATURES = [
    "word_count", "sentence_count", "char_count",
    "avg_word_length", "avg_sentence_length", "shortness_score",
    "lexical_diversity", "sentiment_polarity", "sentiment_subjectivity",
    "positive_word_count", "negative_word_count",
    "positive_word_ratio", "negative_word_ratio",
    "flesch_reading_ease", "flesch_kincaid_grade",
]

# NLP_FEATURES = [
#     "word_count",
#     "avg_sentence_length",
#     "flesch_kincaid_grade",
# ]

FEATURE_SETS = {
    "1": ["FSR"],
    "2": ["FSR", "TDNorm_avg_PE", "TDnorm_subcat_learning"],
    "3": ["FSR", "TDNorm_avg_PE", "TDnorm_subcat_learning", *NLP_FEATURES],
    "4": ["TDNorm_avg_PE", "TDnorm_subcat_learning"],
    "5": ["TDNorm_avg_PE", "TDnorm_subcat_learning",*NLP_FEATURES],
    "6": [*NLP_FEATURES]
}
STRATEGIES = {
    "1": "random_80_20",
    "2": "train_overlap_test_nonoverlap",
    "3": "train_nonoverlap_test_overlap",
}

MODEL_IDS = [f"{family}-{subfamily}" for family, subfamily in product(FEATURE_SETS, STRATEGIES)]

XGB_PARAMS = dict(
    n_estimators=100, max_depth=4, learning_rate=0.05,
    subsample=0.7, colsample_bytree=0.7,
    min_child_weight=3, gamma=0.1, reg_alpha=0.1,
    reg_lambda=1.0, random_state=RANDOM_STATE, eval_metric="logloss",
)


def model_dir(model_id: str) -> Path:
    if model_id not in MODEL_IDS:
        raise ValueError(f"Unknown model {model_id!r}; expected one of {MODEL_IDS}")
    return RESULTS_DIR / model_id
