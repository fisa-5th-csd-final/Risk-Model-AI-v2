import pandas as pd
import numpy as np

# =====================================================
# 데이터 로드
# =====================================================
card = pd.read_csv("card.csv")
print(f"데이터 크기: {card.shape[0]:,}행 × {card.shape[1]}컬럼")

# 숫자형 컬럼을 float32로 변환 (메모리 최적화)
num_cols = card.select_dtypes(include=[np.number]).columns
card[num_cols] = card[num_cols].astype("float32")

# =====================================================
# 주요 카테고리 컬럼 정의
# =====================================================
category_cols = [
    "INTERIOR_AM", "INSUHOS_AM", "OFFEDU_AM", "TRVLEC_AM",
    "FSBZ_AM", "SVCARC_AM", "DIST_AM", "PLSANIT_AM",
    "CLOTHGDS_AM", "AUTO_AM"
]

# =====================================================
# 기본 파생 변수 (비율, 집중도, 엔트로피)
# =====================================================
# 카드 유형 비중
card["credit_ratio"] = card["CRDSL_USE_AM"] / (card["TOT_USE_AM"] + 1)
card["check_ratio"] = card["CNF_USE_AM"] / (card["TOT_USE_AM"] + 1)

# 카테고리별 소비 비율
card["category_total"] = card[category_cols].sum(axis=1)
for c in category_cols:
    card[f"{c}_ratio"] = card[c] / (card["category_total"] + 1)

# 소비 집중도 (상위 3개 카테고리)
ratio_cols = [f"{c}_ratio" for c in category_cols]
card["top3_ratio_sum"] = np.sort(card[ratio_cols].to_numpy(), axis=1)[:, -3:].sum(axis=1)

# 소비 다양성(엔트로피, 벡터화)
ratios = card[ratio_cols].to_numpy(dtype=np.float64)
ratios = np.where(ratios > 0, ratios, 1e-12)  # 로그 안정화
card["spending_entropy"] = -np.sum(ratios * np.log2(ratios), axis=1)

print("소비 엔트로피(다양성) 및 집중도 계산 완료")

# =====================================================
# 소비 트렌드 및 변화율
# =====================================================
card = card.sort_values(["customer_id", "BAS_YH"]).reset_index(drop=True)

# 소비 증감률 / 가속도
card["spend_growth"] = card.groupby("customer_id")["TOT_USE_AM"].pct_change()
card["spend_accel"] = card.groupby("customer_id")["spend_growth"].diff()

# 카드 사용 패턴 변화
card["credit_trend"] = card.groupby("customer_id")["credit_ratio"].diff()
card["check_trend"] = card.groupby("customer_id")["check_ratio"].diff()
card["top3_ratio_trend"] = card.groupby("customer_id")["top3_ratio_sum"].diff()

print("소비 패턴 추세 변수 생성 완료")

# =====================================================
# NaN → 0 대체 (분기 수 부족 고객 보정)
# =====================================================
nan_before = card.isnull().sum().sum()
card = card.fillna(0)
nan_after = card.isnull().sum().sum()
print(f"결측치 보정 완료: {nan_before:,} → {nan_after:,}")

# =====================================================
# 극단값(Outlier) 클리핑 (±3)
# =====================================================
clip_cols = ["spend_growth", "spend_accel"]
for col in clip_cols:
    card[col] = card[col].clip(lower=-3, upper=3)

print("소비 증가율 및 가속도 ±3 클리핑 완료")

# =====================================================
# 고객 단위 요약 (Behavioral Summary)
# =====================================================
agg_dict = {
    "TOT_USE_AM": ["mean", "max", "min", "std"],
    "CRDSL_USE_AM": ["mean", "std"],
    "CNF_USE_AM": ["mean", "std"],
    "credit_ratio": ["mean", "std", "last"],
    "check_ratio": ["mean", "std", "last"],
    "spend_growth": ["mean", "std", "last"],
    "spend_accel": ["mean", "std", "last"],
    "top3_ratio_sum": ["mean", "std", "last"],
    "top3_ratio_trend": ["mean", "std", "last"],
    "spending_entropy": ["mean", "std", "last"],
}

summary_v2 = card.groupby("customer_id").agg(agg_dict)
summary_v2.columns = [f"{col[0]}_{col[1]}" for col in summary_v2.columns]
summary_v2 = summary_v2.reset_index()

# =====================================================
# 고객 기본 속성 병합 (AGE, SEX_CD, MBR_RK)
# =====================================================
base_info = (
    card.groupby("customer_id")[["AGE", "SEX_CD", "MBR_RK"]]
    .last()
    .reset_index()
)
summary_v2 = summary_v2.merge(base_info, on="customer_id", how="left")

# =====================================================
# 최종 저장
# =====================================================
summary_v2 = summary_v2.fillna(0)
summary_v2.to_csv("summary_features_v2.csv", index=False, encoding="utf-8-sig")
print(f"summary_features_v2.csv 저장 완료 → {summary_v2.shape[0]:,}명 / {summary_v2.shape[1]}컬럼")

# =====================================================
# sanity check
# =====================================================
print("\n--- 데이터 샘플 ---")
print(summary_v2.head(3))
print("\n결측치 개수:")
print(summary_v2.isnull().sum().sort_values(ascending=False).head(10))