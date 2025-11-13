import pandas as pd
import numpy as np
import random

def generate_account_v2_fast(summary_path="summary_features_v2.csv",
                             output_path="account_v2.csv",
                             seed=42):
    np.random.seed(seed)
    random.seed(seed)

    df = pd.read_csv(summary_path)
    print(f"summary_features_v2.csv 로드 완료: {df.shape[0]:,}명")

    spend = df["TOT_USE_AM_mean"].clip(lower=1)
    mu, sigma = spend.mean(), spend.std()
    print(f"소비 평균: {mu:.2f}, 표준편차: {sigma:.2f}")

    # 고객별 계좌 수 샘플링 (벡터화)
    account_probs = [0.6, 0.3, 0.1]
    n_acc = np.random.choice([1, 2, 3], size=len(df), p=account_probs)

    # 각 고객을 계좌 수만큼 반복
    repeated_df = df.loc[df.index.repeat(n_acc)].reset_index(drop=True)
    n = len(repeated_df)
    print(f"총 생성 계좌 수 예상: {n:,}개")

    # 급여 및 잔액 계산 (벡터 연산)
    salary_noise = np.random.normal(loc=1.35, scale=0.15, size=n)
    salary = repeated_df["TOT_USE_AM_mean"].values * salary_noise
    salary = np.clip(salary, 0, np.percentile(spend, 99) * 1.5)

    balance_noise = np.random.normal(loc=0.75, scale=0.25, size=n)
    balance = salary * np.clip(balance_noise, 0.2, 1.3)
    balance = np.clip(balance, 0, salary * 1.3)

    # 계좌 ID 생성 (벡터화)
    account_ids = ["AC" + str(random.randint(10**10, 10**11-1)) for _ in range(n)]

    # DataFrame 구성
    account_df = pd.DataFrame({
        "customer_id": repeated_df["customer_id"].values,
        "account_id": account_ids,
        "salary": np.round(salary, 2),
        "balance": np.round(balance, 2)
    })

    # 저장
    account_df.to_csv(output_path, index=False, encoding="utf-8-sig")
    print(f"\n{output_path} 저장 완료 → {len(account_df):,}행 / {account_df.customer_id.nunique():,}명 고객")

    # 분포 출력
    print("\n분포 요약:")
    print(account_df[["salary", "balance"]].describe(percentiles=[.05, .25, .5, .75, .95]))
    return account_df


if __name__ == "__main__":
    generate_account_v2_fast()
