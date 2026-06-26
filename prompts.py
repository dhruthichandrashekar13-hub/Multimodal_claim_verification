from config import (
    OBJECT_PARTS,
    ISSUE_TYPES,
    RISK_FLAGS,
    CLAIM_STATUSES,
    SEVERITIES,
)


def build_evidence_text(evidence_df):
    evidence_lines = []

    for _, row in evidence_df.iterrows():
        evidence_lines.append(
            f"- [{row['claim_object']}] "
            f"{row['applies_to']}: "
            f"{row['minimum_image_evidence']}"
        )

    return "\n".join(evidence_lines)


def get_user_history_text(user_id, user_history_df):
    if user_id in user_history_df.index:
        history = user_history_df.loc[user_id]

        return (
            f"past_claim_count={history['past_claim_count']}, "
            f"accept_claim={history['accept_claim']}, "
            f"manual_review_claim={history['manual_review_claim']}, "
            f"rejected_claim={history['rejected_claim']}, "
            f"last_90_days_claim_count={history['last_90_days_claim_count']}, "
            f"history_flags={history['history_flags']}, "
            f"history_summary={history['history_summary']}"
        )

    return "No history available for this user."


def build_prompt(row, image_ids, user_history_df, evidence_text):
    claim_object = row["claim_object"]
    valid_object_parts = OBJECT_PARTS.get(claim_object, ["unknown"])

    user_history = get_user_history_text(
        row["user_id"],
        user_history_df
    )

    prompt = f"""You are a strict insurance damage claim verification AI.

The submitted IMAGES are the primary source of truth.
The conversation tells you what to check.
User history adds risk context only — it must not override clear visual evidence.

Object type: {claim_object}
Available image IDs (in order shown): {image_ids}

Claim conversation:
{row['user_claim']}

User history:
{user_history}

Minimum evidence checklist (use to judge evidence_standard_met):
{evidence_text}

Inspect every provided image. Then return ONLY a single valid JSON object
(no markdown fences, no extra text) with exactly these fields:

{{
  "evidence_standard_met": true or false,
  "evidence_standard_met_reason": "short reason",
  "risk_flags": ["choose zero or more from: {RISK_FLAGS}, use [\\"none\\"] if none apply"],
  "issue_type": "choose exactly one from: {ISSUE_TYPES}",
  "object_part": "choose exactly one from: {valid_object_parts}",
  "claim_status": "choose exactly one from: {CLAIM_STATUSES}",
  "claim_status_justification": "short, image-grounded explanation, mention image IDs when helpful",
  "supporting_image_ids": ["subset of {image_ids}, or [\\"none\\"] if none support the decision"],
  "valid_image": true or false,
  "severity": "choose exactly one from: {SEVERITIES}"
}}

Rules:
- issue_type must be "none" if the relevant part is visible and shows no issue.
- issue_type must be "unknown" if the issue or object part cannot be determined.
- Use only the exact enum strings provided above.
"""

    return prompt
