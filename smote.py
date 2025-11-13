import pandas as pd
from sklearn.preprocessing import LabelEncoder
from imblearn.over_sampling import SMOTE
import time, psutil

# -----------------------------------------------
# 데이터 불러오기
# -----------------------------------------------
df = pd.read_csv("training_dataset_v2.csv")

print(f"\n원본 데이터 크기: {df.shape}")
print(df["is_delinquent_any"].value_counts())

# -----------------------------------------------
# Feature / Target 분리
# -----------------------------------------------
X = df.drop(columns=["is_delinquent_any", "customer_id"])
y = df["is_delinquent_any"]

# -----------------------------------------------
# 문자형 컬럼(Label Encoding)
# -----------------------------------------------
for col in X.columns:
    if X[col].dtype == "object":
        le = LabelEncoder()
        X[col] = le.fit_transform(X[col])

# -----------------------------------------------
# 메모리 및 시간 측정 시작
# -----------------------------------------------
start = time.time()
mem_before = psutil.virtual_memory().used / (1024 ** 3)
print("\nSMOTE 데이터 증강 시작 (수 분 소요 예상)...")

# -----------------------------------------------
# SMOTE 적용
# -----------------------------------------------
smt = SMOTE(random_state=42)
X_resampled, y_resampled = smt.fit_resample(X, y)

# -----------------------------------------------
# 결과 및 성능 측정
# -----------------------------------------------
mem_after = psutil.virtual_memory().used / (1024 ** 3)
elapsed = (time.time() - start) / 60

print("\nSMOTE 증강 완료!")
print("증강 후 데이터 크기:", X_resampled.shape)
print(y_resampled.value_counts())
print(f"처리 시간: {elapsed:.2f}분")
print(f"메모리 사용량 변화: {mem_after - mem_before:.2f} GB\n")

# -----------------------------------------------
# 증강된 데이터 저장
# -----------------------------------------------
df_resampled = pd.concat(
    [pd.DataFrame(X_resampled, columns=X.columns),
     pd.Series(y_resampled, name="is_delinquent_any")],
    axis=1
)

df_resampled.to_csv("training_dataset_v2_balanced.csv", index=False)
print("'training_dataset_v2_balanced.csv' 저장 완료!")
