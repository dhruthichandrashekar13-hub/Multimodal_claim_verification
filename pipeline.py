import json
import time
import pandas as pd

from config import MODEL, OUTPUT_PATH, MAX_ROWS_PER_RUN
from prompts import build_prompt, build_evidence_text
from utils import (
    safe_get,
    fallback_row,
    load_checkpoint,
    save_checkpoint,
    load_images,
)

COLUMN_ORDER = [
    "user_id",
    "image_paths",
    "user_claim",
    "claim_object",
    "evidence_standard_met",
    "evidence_standard_met_reason",
    "risk_flags",
    "issue_type",
    "object_part",
    "claim_status",
    "claim_status_justification",
    "supporting_image_ids",
    "valid_image",
    "severity",
]


def process_claims(claims_df, user_history_df, evidence_df):
    evidence_text = build_evidence_text(evidence_df)
    checkpoint = load_checkpoint()

    print(f"Loaded checkpoint: {len(checkpoint)} rows already processed")

    quota_exhausted = False
    processed_this_run = 0

    for index, row in claims_df.iterrows():
        row_key = str(index)
        user_id = str(row["user_id"])

        if row_key in checkpoint:
            continue

        if quota_exhausted:
            break

        if processed_this_run >= MAX_ROWS_PER_RUN:
            print(f"\nReached sample limit ({MAX_ROWS_PER_RUN} rows).")
            break

        print(f"\n[{index + 1}/{len(claims_df)}] Processing user {user_id}")

        image_parts, image_ids = load_images(row["image_paths"])

        if len(image_parts) == 0:
            print("No valid images found. Using fallback.")
            result = fallback_row(reason="no_images_found")

        else:
            prompt = build_prompt(
                row,
                image_ids,
                user_history_df,
                evidence_text,
            )

            try:
                response = MODEL.generate_content(
                    [prompt, *image_parts],
                    generation_config={
                        "response_mime_type": "application/json"
                    },
                )

                raw_result = json.loads(response.text)

                result = {
                    "evidence_standard_met": safe_get(
                        raw_result,
                        "evidence_standard_met",
                        False,
                    ),
                    "evidence_standard_met_reason": safe_get(
                        raw_result,
                        "evidence_standard_met_reason",
                        "",
                    ),
                    "risk_flags": ";".join(
                        safe_get(raw_result, "risk_flags", ["none"])
                        or ["none"]
                    ),
                    "issue_type": safe_get(
                        raw_result,
                        "issue_type",
                        "unknown",
                    ),
                    "object_part": safe_get(
                        raw_result,
                        "object_part",
                        "unknown",
                    ),
                    "claim_status": safe_get(
                        raw_result,
                        "claim_status",
                        "not_enough_information",
                    ),
                    "claim_status_justification": safe_get(
                        raw_result,
                        "claim_status_justification",
                        "",
                    ),
                    "supporting_image_ids": ";".join(
                        map(
                            str,
                            safe_get(
                                raw_result,
                                "supporting_image_ids",
                                ["none"],
                            ) or ["none"],
                        )
                    ),
                    "valid_image": safe_get(
                        raw_result,
                        "valid_image",
                        True,
                    ),
                    "severity": safe_get(
                        raw_result,
                        "severity",
                        "unknown",
                    ),
                }

                print(
                    "OK:",
                    result["claim_status"],
                    "/",
                    result["issue_type"],
                )

            except Exception as error:
                error_message = str(error)
                print(f"FAILED: {error_message[:200]}")

                quota_errors = [
                    "429",
                    "RESOURCE_EXHAUSTED",
                    "403",
                    "PERMISSION_DENIED",
                ]

                if any(code in error_message for code in quota_errors):
                    print("\nQuota appears exhausted. Stopping run.")
                    quota_exhausted = True
                    break

                result = fallback_row(reason=error_message[:100])

        checkpoint[row_key] = {
            "user_id": row["user_id"],
            "image_paths": row["image_paths"],
            "user_claim": row["user_claim"],
            "claim_object": row["claim_object"],
            **result,
        }

        save_checkpoint(checkpoint)

        processed_this_run += 1
        time.sleep(1)

    # Only export processed rows (sample mode)
    ordered_rows = [
        checkpoint[key]
        for key in sorted(checkpoint.keys(), key=int)
    ]

    output_df = pd.DataFrame(ordered_rows)[COLUMN_ORDER]
    output_df.to_csv(OUTPUT_PATH, index=False)

    print(f"\nSaved {len(output_df)} sample rows to {OUTPUT_PATH}")
