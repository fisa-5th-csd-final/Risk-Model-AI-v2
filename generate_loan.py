import pandas as pd
import numpy as np
import random
from datetime import datetime, timedelta

# -------------------------------
# summary + account 데이터 로드
# -------------------------------
summary = pd.read_csv("summary_features.csv")
account = pd.read_csv("account.csv")

# 고객 단위 요약
summary_agg = summary.groupby("customer_id", as_index=False).agg({
    "TOT_USE_AM_mean": "mean",
    "spend_volatility": "mean",
    "credit_ratio": "mean"
})

account_agg = account.groupby("customer_id", as_index=False).agg({
    "salary": "mean",
    "balance": "mean",
    "account_type": lambda x: x.mode()[0] if len(x) > 0 else None
})

# 공통 고객만 사용
merged = pd.merge(summary_agg, account_agg, on="customer_id", how="inner")

num_samples = len(merged)
print(f"총 {num_samples}명 고객의 소비 + 재무 특성 반영 중...")

np.random.seed(42)
random.seed(42)

# -------------------------------
# 대출 유형 (loan_type)
# -------------------------------
# 신용카드 비중 높고 급여통장일수록 신용대출(0)
loan_type_prob = (
    merged["credit_ratio"] * 0.6 +
    (merged["account_type"].apply(lambda x: 0.2 if "급여" in str(x) else 0.4))
)
loan_type_prob = np.clip(loan_type_prob, 0, 1)
loan_type = np.random.binomial(1, p=1 - loan_type_prob, size=num_samples)  # 0=신용, 1=담보

# -------------------------------
# 대출금액 (principal_amount)
# 소비금액이 많거나 급여가 높을수록 대출금 증가
# -------------------------------
principal_amount = (
    merged["TOT_USE_AM_mean"] * np.random.uniform(1.2, 2.5, num_samples)
    + merged["salary"] * np.random.uniform(2, 8, num_samples)
)
principal_amount = np.where(
    loan_type == 1, principal_amount * np.random.uniform(1.5, 2.5, num_samples), principal_amount
)
principal_amount = np.clip(principal_amount, 1_000_000, None)

# -------------------------------
# 금리 (interest_rate)
# 소비 높을수록 금리 낮음
# 잔액 많을수록 금리 낮음 (상환능력 좋음)
# 소비 변동성 높으면 금리 높음 (리스크 프리미엄 반영)
# -------------------------------
base_credit_rate = np.random.normal(7, 1.2, num_samples)
base_mortgage_rate = np.random.normal(4, 0.8, num_samples)
interest_rate = np.where(loan_type == 0, base_credit_rate, base_mortgage_rate)

# 소득 높고 잔액 많으면 금리↓, 소비 변동성 크면 금리↑
interest_rate = (
    interest_rate
    - (merged["salary"].rank(pct=True) * 2.5)
    - (merged["balance"].rank(pct=True) * 1.5)
    + (merged["spend_volatility"].rank(pct=True) * 3.0)
)
interest_rate = np.clip(interest_rate, 1.0, 15.0)

# -------------------------------
# 연체 / 완납 확률 계산
# -------------------------------
# 소득·잔액 낮고 소비 변동성 큰 경우 연체 확률↑
risk_score = (
    (1 - merged["salary"].rank(pct=True)) * 0.4 +
    (1 - merged["balance"].rank(pct=True)) * 0.3 +
    (merged["spend_volatility"].rank(pct=True)) * 0.3
)
is_delinquent = (np.random.rand(num_samples) < (0.05 + risk_score * 0.3)).astype(int)

# 잔액이 많거나 소비 안정적이면 완납 확률↑
is_completed = (
    (merged["balance"].rank(pct=True) * 0.6 + (1 - merged["spend_volatility"].rank(pct=True)) * 0.4) > 0.7
).astype(int)

# -------------------------------
# 잔여 원금 및 기타 정보
# -------------------------------
remaining_principal = principal_amount * np.where(
    is_completed == 1,
    np.random.uniform(0.0, 0.1, num_samples),
    np.random.uniform(0.1, 1.0, num_samples)
)

interest_type = np.random.choice([0, 1], size=num_samples, p=[0.6, 0.4])
repayment_method = np.random.choice([0, 1, 2], size=num_samples, p=[0.5, 0.3, 0.2])

start_date = datetime(2020, 1, 1)
repayment_date = [
    (start_date + timedelta(days=random.randint(365, 365 * 5))).strftime("%Y-%m-%d")
    for _ in range(num_samples)
]

# -------------------------------
# 최종 DataFrame 생성
# -------------------------------
loan_ids = [f"L{str(i + 1).zfill(11)}" for i in range(num_samples)]

loan_df = pd.DataFrame({
    "customer_id": merged["customer_id"],
    "loan_id": loan_ids,
    "loan_type": loan_type,
    "principal_amount": principal_amount.round(2),
    "remaining_principal": remaining_principal.round(2),
    "interest_rate": interest_rate.round(2),
    "interest_type": interest_type,
    "repayment_method": repayment_method,
    "repayment_date": repayment_date,
    "is_completed": is_completed,
    "is_delinquent": is_delinquent
})

# -------------------------------
# 저장
# -------------------------------
loan_df.to_csv("loan_with_summary_and_account.csv", index=False)
print("소비 + 재무 특성을 반영한 realistic synthetic loan dataset 생성 완료!")
