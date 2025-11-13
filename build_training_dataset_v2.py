import pandas as pd
import numpy as np

# ==========================================================
# 파일 로드
# ==========================================================
summary_path = "summary_features_v2.csv"
account_path = "account_v2.csv"
loan_path = "loan_v2.csv"
output_path = "training_dataset_v2.csv"

summary = pd.read_csv(summary_path)
account = pd.read_csv(account_path)
loan = pd.read_csv(loan_path)

print(f"summary_features_v2.csv 로드 완료: {summary.shape}")
print(f"account_v2.csv 로드 완료: {account.shape}")
print(f"loan_v2.csv 로드 완료: {loan.shape}")

# ==========================================================
# 계좌 단위 → 고객 단위 요약
# ==========================================================
acc_summary = (
    account.groupby("customer_id")
    .agg({
        "salary": ["mean", "max", "min", "std"],
        "balance": ["mean", "max", "min", "std"]
    })
)
acc_summary.columns = [f"{col[0]}_{col[1]}" for col in acc_summary.columns]
acc_summary = acc_summary.reset_index()

print(f"계좌 요약 완료 → {acc_summary.shape[1]}개 feature 생성")

# ==========================================================
# 대출 테이블 가공 (파생 변수 생성)
# ==========================================================
loan["repayment_ratio"] = loan["remaining_principal"] / (loan["principal_amount"] + 1)
loan["loan_to_income"] = loan["principal_amount"] / (loan["principal_amount"].mean() + 1)
loan["loan_to_remaining"] = loan["remaining_principal"] / (loan["principal_amount"] + 1)

# 고객 단위 요약
loan_summary = (
    loan.groupby("customer_id")
    .agg({
        "principal_amount": ["mean", "max", "min", "std"],
        "remaining_principal": ["mean", "max", "min", "std"],
        "interest_rate": ["mean", "max", "min", "std"],
        "repayment_ratio": ["mean"],
        "loan_type": ["mean"],
        "is_completed": ["mean"],
        "is_delinquent": ["max"],  # 고객 기준 연체 여부 (1건이라도 연체면 1)
    })
)
loan_summary.columns = [f"{col[0]}_{col[1]}" for col in loan_summary.columns]
loan_summary = loan_summary.reset_index()

print(f"대출 요약 완료 → {loan_summary.shape[1]}개 feature 생성")

# ==========================================================
# 병합 (summary + account + loan)
# ==========================================================
merged = (
    summary
    .merge(acc_summary, on="customer_id", how="left")
    .merge(loan_summary, on="customer_id", how="left")
)

print(f"병합 완료 → {merged.shape[0]}명 / {merged.shape[1]}컬럼")

# ==========================================================
# 파생 변수 추가
# ==========================================================
merged["balance_to_loan_ratio"] = merged["balance_mean"] / (merged["principal_amount_mean"] + 1)
merged["income_to_loan_ratio"] = merged["salary_mean"] / (merged["principal_amount_mean"] + 1)
merged["debt_to_income_ratio"] = merged["remaining_principal_mean"] / (merged["salary_mean"] + 1)
merged["loan_usage_ratio"] = merged["remaining_principal_mean"] / (merged["principal_amount_max"] + 1)

# ==========================================================
# 결측치 처리
# ==========================================================
numeric_cols = merged.select_dtypes(include=[np.number]).columns
merged[numeric_cols] = merged[numeric_cols].fillna(0)

cat_cols = merged.select_dtypes(include=["object"]).columns
merged[cat_cols] = merged[cat_cols].fillna("unknown")

# ==========================================================
# 타깃 정의
# ==========================================================
merged["is_delinquent_any"] = merged["is_delinquent_max"]
merged = merged.drop(columns=["is_delinquent_max"], errors="ignore")

print("타깃 변수(`is_delinquent_any`) 생성 완료")

# ==========================================================
# 저장
# ==========================================================
merged.to_csv(output_path, index=False, encoding="utf-8-sig")
print(f"\n{output_path} 저장 완료 → {merged.shape[0]:,}행 × {merged.shape[1]}컬럼")

# ==========================================================
# sanity check
# ==========================================================
print("\n--- 데이터 요약 ---")
print(merged[["is_delinquent_any"]].value_counts(normalize=True))
print("\n결측치 상위 10개:")
print(merged.isnull().sum().sort_values(ascending=False).head(10))
