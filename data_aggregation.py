import pandas as pd
import numpy as np

# 데이터 불러오기
df = pd.read_csv("card.csv")

# 카테고리 컬럼 목록
category_cols = [
    'INTERIOR_AM', 'INSUHOS_AM', 'OFFEDU_AM', 'TRVLEC_AM', 'FSBZ_AM',
    'SVCARC_AM', 'DIST_AM', 'PLSANIT_AM', 'CLOTHGDS_AM', 'AUTO_AM'
]

# 기본 전처리 (결측치 0으로 채우기)
df[category_cols + ['TOT_USE_AM', 'CRDSL_USE_AM', 'CNF_USE_AM']] = (
    df[category_cols + ['TOT_USE_AM', 'CRDSL_USE_AM', 'CNF_USE_AM']].fillna(0)
)

# 사용자별 요약 통계 (평균, 표준편차, 최대, 최소)
agg_dict = {
    'TOT_USE_AM': ['mean', 'std', 'max', 'min'],
    'CRDSL_USE_AM': 'mean',
    'CNF_USE_AM': 'mean'
}
for c in category_cols:
    agg_dict[c] = 'mean'

user_summary = (
    df.groupby(['customer_id', 'AGE', 'SEX_CD', 'MBR_RK'])
      .agg(agg_dict)
      .reset_index()
)

# 컬럼명 정리
user_summary.columns = ['_'.join(col).strip('_') for col in user_summary.columns.values]

# 소비 구조 파생 피처
user_summary['credit_ratio'] = (
    user_summary['CRDSL_USE_AM_mean'] / (user_summary['TOT_USE_AM_mean'] + 1e-6)
)
user_summary['debit_ratio'] = (
    user_summary['CNF_USE_AM_mean'] / (user_summary['TOT_USE_AM_mean'] + 1e-6)
)

# 카테고리별 비율
for c in category_cols:
    ratio_col = c.replace('_AM', '_ratio')
    user_summary[ratio_col] = (
        user_summary[f'{c}_mean'] / (user_summary['TOT_USE_AM_mean'] + 1e-6)
    )

# 소비 변동성 (소비 안정성 지표)
user_summary['spend_volatility'] = (
    user_summary['TOT_USE_AM_std'] / (user_summary['TOT_USE_AM_mean'] + 1e-6)
)

# 주요 소비 카테고리 (비중 가장 높은 항목)
user_summary['top_category'] = user_summary[
    [c.replace('_AM', '_ratio') for c in category_cols]
].idxmax(axis=1).str.replace('_ratio', '')

# 소비 집중도 (상위 3개 카테고리의 합)
ratio_cols = [c.replace('_AM', '_ratio') for c in category_cols]
user_summary['top3_ratio_sum'] = (
    np.sort(user_summary[ratio_cols].values, axis=1)[:, -3:].sum(axis=1)
)

# 파생소득/여력 지표 (예시: 신용카드 소비액 대비 총소비, 소비 대비 분산도 등)
user_summary['card_usage_ratio'] = (
    (user_summary['CRDSL_USE_AM_mean'] + user_summary['CNF_USE_AM_mean'])
    / (user_summary['TOT_USE_AM_mean'] + 1e-6)
)

# 스케일링 전 로그변환 (극단치 완화)
user_summary['log_total_spend'] = np.log1p(user_summary['TOT_USE_AM_mean'])

# 등급을 순서형으로 매핑 (모델 입력용)
rank_map = {21:4, 22:3, 23:2, 24:1, 25:0}
user_summary['MBR_RK_enc'] = user_summary['MBR_RK'].map(rank_map)

# 불필요 컬럼 정리
final_features = user_summary[[
    'customer_id', 'AGE', 'SEX_CD', 'MBR_RK_enc', 
    'TOT_USE_AM_mean', 'TOT_USE_AM_std', 'spend_volatility',
    'credit_ratio', 'debit_ratio', 'card_usage_ratio',
    'top_category', 'top3_ratio_sum', 'log_total_spend'
] + [c.replace('_AM', '_ratio') for c in category_cols]]

# CSV로 저장
output_path = "summary_features.csv"
final_features.to_csv(output_path, index=False, encoding='utf-8-sig')
