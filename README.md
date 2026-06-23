# Multimodal_claim_verification
Hackathon project: multimodal AI system for insurance damage claim verification with structured schema-based predictions.

Developed as part of the **HackerRank Orchestrate Hackathon (June 2026)**.

## Features

- Image-based damage assessment using Gemini Vision
- Structured schema-based claim verification
- Damage type and severity prediction
- Risk-aware evidence review
- Checkpointing for API quota recovery

## Tech Stack

- Python
- Pandas
- Google Gemini API
- Prompt Engineering

## Sample Output

| user_id | issue_type | claim_status | severity |
|---------|------------|--------------|----------|
| user_002 | scratch | supported | medium |
| user_005 | dent | supported | medium |
| user_004 | glass_shatter | supported | high |

## Limitations

- Depends on Gemini API quota
- Prediction quality depends on image quality
- Repository includes sample predictions only

## AI-Assisted Development Disclosure

This project was built during a hackathon where AI-assisted development was explicitly allowed.

LLM tools such as ChatGPT and Claude were used for code generation, debugging, refactoring, and architectural iteration.

Final testing, debugging decisions, evaluation, and repository curation were performed by me.

## Author

**Dhruthi Chandrashekar**
