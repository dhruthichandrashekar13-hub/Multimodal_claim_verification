import os
import pandas as pd
import google.generativeai as genai


# =========================
# PATH CONFIGURATION
# =========================
DATASET_DIR = "dataset"

CLAIMS_PATH = os.path.join(DATASET_DIR, "claims.csv")
USER_HISTORY_PATH = os.path.join(DATASET_DIR, "user_history.csv")
EVIDENCE_REQUIREMENTS_PATH = os.path.join(DATASET_DIR, "evidence_requirements.csv")

CHECKPOINT_PATH = os.path.join(DATASET_DIR, "output_checkpoint.json")
OUTPUT_PATH = os.path.join(DATASET_DIR, "sample_predictions.csv")


# =========================
# MODEL CONFIGURATION
# =========================
MODEL_NAME = "gemini-2.5-flash-lite"

API_KEY = os.getenv("GEMINI_API_KEY")
if not API_KEY:
    raise ValueError("GEMINI_API_KEY not found in environment variables")

genai.configure(api_key=API_KEY)
MODEL = genai.GenerativeModel(MODEL_NAME)


# =========================
# ENUM CONSTANTS
# =========================
ISSUE_TYPES = [
    "dent",
    "scratch",
    "crack",
    "glass_shatter",
    "broken_part",
    "missing_part",
    "torn_packaging",
    "crushed_packaging",
    "water_damage",
    "stain",
    "none",
    "unknown",
]

OBJECT_PARTS = {
    "car": [
        "front_bumper",
        "rear_bumper",
        "door",
        "hood",
        "windshield",
        "side_mirror",
        "headlight",
        "taillight",
        "fender",
        "quarter_panel",
        "body",
        "unknown",
    ],
    "laptop": [
        "screen",
        "keyboard",
        "trackpad",
        "hinge",
        "lid",
        "corner",
        "port",
        "base",
        "body",
        "unknown",
    ],
    "package": [
        "box",
        "package_corner",
        "package_side",
        "seal",
        "label",
        "contents",
        "item",
        "unknown",
    ],
}

RISK_FLAGS = [
    "none",
    "blurry_image",
    "cropped_or_obstructed",
    "low_light_or_glare",
    "wrong_angle",
    "wrong_object",
    "wrong_object_part",
    "damage_not_visible",
    "claim_mismatch",
    "possible_manipulation",
    "non_original_image",
    "text_instruction_present",
    "user_history_risk",
    "manual_review_required",
]

CLAIM_STATUSES = [
    "supported",
    "contradicted",
    "not_enough_information",
]

SEVERITIES = [
    "none",
    "low",
    "medium",
    "high",
    "unknown",
]

MAX_ROWS_PER_RUN = 5
# =========================
# DATA LOADING
# =========================
def load_datasets():
    claims_df = pd.read_csv(CLAIMS_PATH)

    user_history_df = pd.read_csv(USER_HISTORY_PATH)
    user_history_df = user_history_df.set_index("user_id")

    evidence_df = pd.read_csv(EVIDENCE_REQUIREMENTS_PATH)

    return claims_df, user_history_df, evidence_df
