import pandas as pd
import numpy as np
import random

def generate_account(summary_path="summary_features.csv", output_path="account.csv", max_accounts=3, seed=42):
    np.random.seed(seed)
    random.seed(seed)
    df = pd.read_csv(summary_path)

    accounts = []
    for _, row in df.iterrows():
        n_acc = np.random.randint(1, max_accounts + 1)
        for _ in range(n_acc):
            salary = row["TOT_USE_AM_mean"] * (1.2 + 0.5 * (1 - row["spend_volatility"])) * np.random.uniform(0.9, 1.1)
            balance = salary * (1 - row["credit_ratio"] * 0.3) * np.random.uniform(0.8, 1.2)
            balance = max(balance, 0)

            accounts.append({
                "customer_id": row["customer_id"],
                "account_id": f"AC{random.randint(10**10, 10**11)}",
                "salary": round(salary, 2),
                "balance": round(balance, 2),
                "account_type": np.random.choice(["급여통장", "저축통장", "CMA", "생활비통장"], p=[0.4, 0.3, 0.1, 0.2])
            })

    account_df = pd.DataFrame(accounts)
    account_df.to_csv(output_path, index=False, encoding="utf-8-sig")
    print(f"{output_path} 생성 완료 ({len(account_df):,}행)")
    return account_df

if __name__ == "__main__":
    generate_account()
