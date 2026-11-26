import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split
import os

print("🤖 [AI 학습 모듈] 모델 학습 시작")
dataset_filename = "sensor_dataset.csv"

if not os.path.exists(dataset_filename):
    print(f"❌ [오류] '{dataset_filename}' 파일이 없습니다.")
    exit()

df = pd.read_csv(dataset_filename, on_bad_lines='skip')
X = df[["pir", "motion_mean", "motion_std", "still_mean", "still_std"]]
y = df["label"]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

print("🌲 RandomForest 모델 학습 중...")
model = RandomForestClassifier(n_estimators=100, max_depth=5, random_state=42)
model.fit(X_train, y_train)

y_pred = model.predict(X_test)
acc = accuracy_score(y_test, y_pred)
print(f"✅ 검증 정확도: {acc * 100:.2f}%")
print(classification_report(y_test, y_pred))

joblib.dump(model, "ai_model.pkl")
print("💾 'ai_model.pkl' 저장 완료!")