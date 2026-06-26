from config import load_datasets
from pipeline import process_claims


def main():
    claims_df, user_history_df, evidence_df = load_datasets()

    print(f"Total claims: {len(claims_df)}")

    process_claims(
        claims_df,
        user_history_df,
        evidence_df,
    )


if __name__ == "__main__":
    main()
