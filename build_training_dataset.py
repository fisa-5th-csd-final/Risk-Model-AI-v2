import pandas as pd
import numpy as np

def build_training_dataset(
    summary_path="summary_features.csv",
    account_path="account.csv",
    loan_path="loan.csv",
    output_path="training_dataset.csv"
):
    print("데이터 로드 중...")
    summary = pd.read_csv(summary_path)
    account = pd.read_csv(account_path)
    loan = pd.read_csv(loan_path)

    # Account 집계
    print("Account 데이터 요약 중...")
    account_agg = (
        account.groupby("customer_id")
        .agg({
            "salary": ["mean", "max", "min"],
            "balance": ["mean", "max", "min"],
            "account_id": "count"
        })
    )
    account_agg.columns = [
        "avg_salary", "max_salary", "min_salary",
        "avg_balance", "max_balance", "min_balance",
        "num_accounts"
    ]
    account_agg = account_agg.reset_index()

    # Loan 집계
    print("Loan 데이터 요약 중...")
    loan_agg = (
        loan.groupby("customer_id")
        .agg({
            "principal_amount": ["sum", "mean", "max"],
            "remaining_principal": ["sum", "mean"],
            "interest_rate": "mean",
            "loan_id": "count",
            "is_delinquent": ["mean", "max"]
        })
    )
    loan_agg.columns = [
        "total_principal", "avg_principal", "max_principal",
        "total_remaining", "avg_remaining",
        "avg_interest_rate", "num_loans",
        "is_delinquent_rate", "is_delinquent_any"
    ]
    loan_agg = loan_agg.reset_index()

    # 병합
    print("데이터 병합 중...")
    merged = (
        summary
        .merge(account_agg, on="customer_id", how="left")
        .merge(loan_agg, on="customer_id", how="left")
    )

    # 결측치
    print("결측치 처리 중...")
    numeric_cols = merged.select_dtypes(include=[np.number]).columns
    merged[numeric_cols] = merged[numeric_cols].fillna(0)
    categorical_cols = merged.select_dtypes(include=["object"]).columns
    merged[categorical_cols] = merged[categorical_cols].fillna("unknown")

    # 파생 피처
    print("파생 피처 생성 중...")
    merged["debt_to_income_ratio"] = merged["total_principal"] / (merged["avg_salary"] * 12 + 1e-6)
    merged["balance_to_debt_ratio"] = merged["avg_balance"] / (merged["total_remaining"] + 1e-6)

    merged.to_csv(output_path, index=False, encoding="utf-8-sig")
    print(f"병합 완료! {output_path}")
    print(f"최종 데이터셋: {merged.shape[0]:,}행 × {merged.shape[1]}컬럼")

    return merged


if __name__ == "__main__":
    build_training_dataset()
