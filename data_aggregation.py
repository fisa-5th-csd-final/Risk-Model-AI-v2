import pandas as pd
import numpy as np

# 데이터 불러오기
df = pd.read_csv("card.csv")

# 카테고리 컬럼
category_cols = [
    'INTERIOR_AM', 'INSUHOS_AM', 'OFFEDU_AM', 'TRVLEC_AM', 'FSBZ_AM',
    'SVCARC_AM', 'DIST_AM', 'PLSANIT_AM', 'CLOTHGDS_AM', 'AUTO_AM'
]

# 결측치 0 처리
cols_to_fill = category_cols + ['TOT_USE_AM', 'CRDSL_USE_AM', 'CNF_USE_AM']
df[cols_to_fill] = df[cols_to_fill].fillna(0)

# 사용자별 집계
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

user_summary.columns = ['_'.join(col).strip('_') for col in user_summary.columns.values]

# 0 소비 고객 제거
user_summary = user_summary.query("TOT_USE_AM_mean > 0").copy()

# 신용/체크 비율
user_summary['credit_ratio'] = (
    user_summary['CRDSL_USE_AM_mean'] / user_summary['TOT_USE_AM_mean']
).clip(0, 1)

user_summary['debit_ratio'] = (
    user_summary['CNF_USE_AM_mean'] / user_summary['TOT_USE_AM_mean']
).clip(0, 1)

# 소비 변동성
user_summary['spend_volatility'] = (
    user_summary['TOT_USE_AM_std'].fillna(0) / user_summary['TOT_USE_AM_mean']
).clip(0, 3)

# 카테고리 비율
for c in category_cols:
    ratio_col = c.replace('_AM', '_ratio')
    user_summary[ratio_col] = (
        user_summary[f'{c}_mean'] / user_summary['TOT_USE_AM_mean']
    ).clip(0, 1)

# 주요 소비 카테고리
user_summary['top_category'] = (
    user_summary[[c.replace('_AM', '_ratio') for c in category_cols]]
    .idxmax(axis=1)
    .str.replace('_ratio', '')
)

# 상위 3개 비율 합
ratio_cols = [c.replace('_AM', '_ratio') for c in category_cols]
user_summary['top3_ratio_sum'] = (
    np.sort(user_summary[ratio_cols].values, axis=1)[:, -3:].sum(axis=1)
).clip(0, 1)

# 카드 사용 비율
user_summary['card_usage_ratio'] = (
    (user_summary['CRDSL_USE_AM_mean'] + user_summary['CNF_USE_AM_mean'])
    / user_summary['TOT_USE_AM_mean']
).clip(0, 1)

# 로그변환
user_summary['log_total_spend'] = np.log1p(user_summary['TOT_USE_AM_mean'])

# 회원등급 매핑
rank_map = {21: 4, 22: 3, 23: 2, 24: 1, 25: 0}
user_summary['MBR_RK_enc'] = user_summary['MBR_RK'].map(rank_map).fillna(0)

# 최종 선택 컬럼
final_features = user_summary[[
    'customer_id', 'AGE', 'SEX_CD', 'MBR_RK_enc',
    'TOT_USE_AM_mean', 'TOT_USE_AM_std', 'spend_volatility',
    'credit_ratio', 'debit_ratio', 'card_usage_ratio',
    'top_category', 'top3_ratio_sum', 'log_total_spend'
] + [c.replace('_AM', '_ratio') for c in category_cols]]

final_features.to_csv("summary_features.csv", index=False, encoding="utf-8-sig")
