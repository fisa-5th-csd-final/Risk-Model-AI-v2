import pandas as pd
import numpy as np

# ======================================
# 데이터 로드
# ======================================
path = "training_dataset_v2_balanced.csv"
print(f"원본 파일 불러오는 중... ({path})")

df = pd.read_csv(path)
print(f"데이터 로드 완료: {df.shape[0]:,}행 × {df.shape[1]}컬럼\n")

# ======================================
# 고상관 피처 제거
# ======================================
# 높은 상관관계(>0.95) 피처쌍을 기반으로 중복 컬럼 제거
drop_cols = [
    "principal_amount_max",
    "salary_max",
    "salary_min",
    "balance_max",
    "balance_min"
]

df = df.drop(columns=drop_cols, errors="ignore")
print(f"중복 피처 제거 완료 → {len(drop_cols)}개 삭제\n")

# ======================================
# 금액형 변수 로그 변환
# ======================================
# 로그 스케일링할 후보 컬럼
log_cols = [
    "TOT_USE_AM_mean", "TOT_USE_AM_max", "TOT_USE_AM_min",
    "salary_mean",
    "balance_mean",
    "principal_amount_mean",
    "remaining_principal_mean",
    "remaining_principal_max",
    "remaining_principal_min",
    "loan_usage_ratio"
]

for col in log_cols:
    if col in df.columns:
        df[col] = np.log1p(df[col])  # log(1 + x) 변환
        print(f"로그 변환 완료: {col}")

print("\n금액형 피처 로그 변환 완료\n")

# ======================================
# 음수값 존재 확인 (단순 검증)
# ======================================
neg_cols = df.select_dtypes(include=[np.number]).columns[(df.select_dtypes(include=[np.number]) < 0).any()]
if len(neg_cols) > 0:
    print("음수값 포함 컬럼 (정상적 변동률 변수):")
    print(list(neg_cols))
else:
    print("음수값 없음")

# ======================================
# 결과 저장
# ======================================
output_path = "training_dataset_v2_cleaned.csv"
df.to_csv(output_path, index=False)
print(f"\n정제본 CSV 저장 완료 → {output_path}")
print(f"최종 크기: {df.shape[0]:,}행 × {df.shape[1]}컬럼")
