import os
import json
from config import CHECKPOINT_PATH


def safe_get(data, key, default):
    value = data.get(key, default)
    return value if value is not None else default


def fallback_row(reason="model_call_failed"):
    return {
        "evidence_standard_met": False,
        "evidence_standard_met_reason": f"Automated review failed: {reason}",
        "risk_flags": "manual_review_required",
        "issue_type": "unknown",
        "object_part": "unknown",
        "claim_status": "not_enough_information",
        "claim_status_justification": (
            "Could not be automatically verified; flagged for manual review."
        ),
        "supporting_image_ids": "none",
        "valid_image": False,
        "severity": "unknown",
    }


def load_checkpoint():
    if os.path.exists(CHECKPOINT_PATH):
        with open(CHECKPOINT_PATH, "r") as file:
            return json.load(file)
    return {}


def save_checkpoint(checkpoint):
    with open(CHECKPOINT_PATH, "w") as file:
        json.dump(checkpoint, file, indent=2)


def load_images(image_paths_str, dataset_dir="dataset"):
    image_parts = []
    image_ids = []

    for image_path in str(image_paths_str).split(";"):
        image_path = image_path.strip()

        full_path = (
            image_path
            if image_path.startswith(dataset_dir)
            else os.path.join(dataset_dir, image_path)
        )

        image_id = os.path.splitext(os.path.basename(image_path))[0]

        try:
            with open(full_path, "rb") as image_file:
                image_parts.append(
                    {
                        "mime_type": "image/jpeg",
                        "data": image_file.read(),
                    }
                )
                image_ids.append(image_id)

        except FileNotFoundError:
            print(f"Image not found: {full_path}")

    return image_parts, image_ids
