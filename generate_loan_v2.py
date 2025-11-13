import pandas as pd
import numpy as np
import random
from datetime import datetime, timedelta

def generate_augmented_loans_fast(summary_path="summary_features_v2.csv",
                                  account_path="account_v2.csv",
                                  output_path="loan_v2.csv",
                                  seed=42):
    np.random.seed(seed)
    random.seed(seed)

    # ============================================================
    # 데이터 로드 및 병합
    # ============================================================
    summary = pd.read_csv(summary_path)
    account = pd.read_csv(account_path)

    print(f"summary_features_v2.csv: {summary.shape[0]:,}명")
    print(f"account_v2.csv: {account.shape[0]:,}행")

    acc_summary = (
        account.groupby("customer_id")[["salary", "balance"]]
        .mean()
        .rename(columns={"salary": "avg_salary", "balance": "avg_balance"})
        .reset_index()
    )

    df = summary.merge(acc_summary, on="customer_id", how="left")
    print(f"병합 완료 → {df.shape[0]:,}명 고객 데이터 준비 완료")

    n = len(df)
    customers = df["customer_id"].values
    income = np.maximum(df["avg_salary"].fillna(200).values, 1)
    balance = np.maximum(df["avg_balance"].fillna(100).values, 1)
    spend = np.maximum(df["TOT_USE_AM_mean"].fillna(200).values, 1)
    grade = df["MBR_RK"].fillna(25).astype(int).values

    # ============================================================
    # 통계 기반 확률 분포 정의
    # ============================================================
    loan_type = np.random.choice([0, 1], size=n, p=[0.7, 0.3])
    interest_rate = np.where(
        loan_type == 0,
        np.random.normal(7.5, 1.2, n),  # 신용
        np.random.normal(4.8, 0.8, n)   # 담보
    )
    interest_rate = np.clip(interest_rate, 2.5, 12)

    # ------------------------------------------------------------
    # 대출 원금 및 남은 원금 (벡터화된 로그정규 + 베타 분포)
    # ------------------------------------------------------------
    base = income * np.random.uniform(2.0, 3.5, n)
    noise = np.random.lognormal(mean=0, sigma=0.3, size=n)
    principal = np.clip(base * noise, 100, 8000)
    remaining_ratio = np.random.beta(2, 2, n) * 0.8 + 0.2
    remaining = principal * remaining_ratio

    # ------------------------------------------------------------
    # 상환 및 금리 정보
    # ------------------------------------------------------------
    repayment_method = np.random.choice([0, 1, 2], size=n, p=[0.6, 0.3, 0.1])
    interest_type = np.random.choice([0, 1], size=n, p=[0.6, 0.4])
    repayment_date = [
        (datetime(2025, 1, 1) + timedelta(days=int(x))).strftime("%Y-%m-%d")
        for x in np.random.randint(30, 1080, size=n)
    ]

    # ------------------------------------------------------------
    # 상환 완료 여부
    # ------------------------------------------------------------
    is_completed = (remaining < principal * 0.25).astype(int)

    # ------------------------------------------------------------
    # 연체 확률 (벡터화된 증강)
    # ------------------------------------------------------------
    risk_score = (
        (spend / (income + 1)) * 0.2 +
        (interest_rate / 10) * 0.2 +
        ((grade - 21) / 5) * 0.1
    )
    delinquency_prob = np.clip(np.random.beta(2 + 1.5 * risk_score, 12), 0, 0.4)
    is_delinquent = (np.random.rand(n) < delinquency_prob).astype(int)

    # ------------------------------------------------------------
    # Clipping (3σ 안정화)
    # ------------------------------------------------------------
    upper_limit = np.percentile(df["TOT_USE_AM_mean"], 99) * 10
    principal = np.clip(principal, 0, upper_limit)
    remaining = np.clip(remaining, 0, principal)

    # ------------------------------------------------------------
    # DataFrame 구성
    # ------------------------------------------------------------
    loan_df = pd.DataFrame({
        "customer_id": customers,
        "loan_id": [f"LN{random.randint(10**10, 10**11-1)}" for _ in range(n)],
        "loan_type": loan_type,
        "principal_amount": np.round(principal, 2),
        "remaining_principal": np.round(remaining, 2),
        "interest_rate": np.round(interest_rate, 2),
        "interest_type": interest_type,
        "repayment_method": repayment_method,
        "repayment_date": repayment_date,
        "is_completed": is_completed,
        "is_delinquent": is_delinquent
    })

    # ============================================================
    # outlier clipping (학습 안정화)
    # ============================================================
    for col in ["principal_amount", "remaining_principal"]:
        upper = loan_df[col].quantile(0.995)
        loan_df[col] = np.clip(loan_df[col], 0, upper)

    # ============================================================
    # 저장
    # ============================================================
    loan_df.to_csv(output_path, index=False, encoding="utf-8-sig")

    print(f"\n{output_path} 생성 완료 → {len(loan_df):,}행 / {loan_df.customer_id.nunique():,}명 고객")
    print("평균 금리:", round(loan_df["interest_rate"].mean(), 2))
    print("연체 고객 비율:", round(loan_df["is_delinquent"].mean() * 100, 2), "%")
    print("상환 완료 비율:", round(loan_df["is_completed"].mean() * 100, 2), "%")

    return loan_df


if __name__ == "__main__":
    generate_augmented_loans_fast()
