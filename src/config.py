from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

DATA_RAW = ROOT / "data" / "raw"
DATA_INTERIM = ROOT / "data" / "interim"
DATA_PROCESSED = ROOT / "data" / "processed"
REPORTS_FIGURES = ROOT / "reports" / "figures"

for p in [DATA_RAW, DATA_INTERIM, DATA_PROCESSED, REPORTS_FIGURES]:
    p.mkdir(parents=True, exist_ok=True)

# Input files
KAGGLE_DATASET = "gauravduttakiit/resume-dataset"
RAW_RESUME_FILE = DATA_RAW / "UpdatedResumeDataSet.csv"

# Column names (aliases handled in code too)
TEXT_COL_CANDIDATES = ["resume_text", "Resume", "cleaned_resume", "text"]
TARGET_COL_CANDIDATES = ["category", "Category", "label"]
JOB_TEXT_COL_CANDIDATES = ["job_description", "Job Description", "description", "text"]

# Output files
DATASET_PKL = DATA_INTERIM / "01_dataset.pkl"
PREPROCESSED_PKL = DATA_INTERIM / "02_preprocessed.pkl"
FREQ_CSV = DATA_PROCESSED / "03_top_words.csv"
TOPICS_CSV = DATA_PROCESSED / "04_topics.csv"
SIMILARITY_CSV = DATA_PROCESSED / "05_similarity_scores.csv"
CLASSIFICATION_PKL = DATA_PROCESSED / "06_classification_results.pkl"

# Visualization outputs
WORDCLOUD_PNG = REPORTS_FIGURES / "wordcloud.png"
TOP_WORDS_PNG = REPORTS_FIGURES / "top_words.png"
TOPIC_DISTRIBUTION_PNG = REPORTS_FIGURES / "topic_distribution.png"
SIMILARITY_PNG = REPORTS_FIGURES / "similarity_scores.png"
CONFUSION_MATRIX_PNG = REPORTS_FIGURES / "confusion_matrix.png"
CLASS_DISTRIBUTION_PNG = REPORTS_FIGURES / "class_distribution.png"

# NLP settings
MIN_DF = 2
MAX_DF = 0.95
MAX_FEATURES = 3000
N_TOP_WORDS = 20
N_TOPICS = 5
TOP_K_SIMILARITY = 20

# ML settings
RANDOM_STATE = 42
TEST_SIZE = 0.2
CV_FOLDS = 3