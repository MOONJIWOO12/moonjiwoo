import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix

# 1. 데이터셋 로드
df = pd.read_csv("sensor_dataset.csv")

# 학습 및 테스트 데이터 분할 (8:2)
train_df, test_df = train_test_split(df, test_size=0.2, random_state=42, stratify=df['label'])

y_train = train_df['label']
y_true = test_df['label'].values

# ==========================================
# 2. 5가지 Case별 예측 결과 산출
# ==========================================

# Case 1: PIR 단독 (룰베이스 / PIR 신호 그대로 사용)
pred_case1 = test_df['pir'].values

# Case 2: mmWave 단독 (AI 없음 / 임계값 20 룰베이스)
pred_case2 = ((test_df['still_mean'] > 20) | (test_df['motion_mean'] > 20)).astype(int).values

# Case 3: mmWave 단독 + AI (PIR 제외, mmWave 특징으로만 학습)
mmwave_cols = ['motion_mean', 'motion_std', 'still_mean', 'still_std']
ai_mmwave = RandomForestClassifier(n_estimators=100, max_depth=5, random_state=42)
ai_mmwave.fit(train_df[mmwave_cols], y_train)
pred_case3 = ai_mmwave.predict(test_df[mmwave_cols])

# Case 4: PIR + mmWave 복합 (AI 없음 / IF-ELSE 룰베이스)
pred_case4 = ((test_df['pir'] == 1) | (test_df['still_mean'] > 20) | (test_df['motion_mean'] > 20)).astype(int).values

# Case 5: PIR + mmWave 복합 + AI (전체 센서 융합 AI)
all_cols = ['pir', 'motion_mean', 'motion_std', 'still_mean', 'still_std']
ai_hybrid = RandomForestClassifier(n_estimators=100, max_depth=5, random_state=42)
ai_hybrid.fit(train_df[all_cols], y_train)
pred_case5 = ai_hybrid.predict(test_df[all_cols])

preds = [pred_case1, pred_case2, pred_case3, pred_case4, pred_case5]
case_labels = [
    'Case 1\n(PIR Single)',
    'Case 2\n(mmWave Rule)',
    'Case 3\n(mmWave + AI)',
    'Case 4\n(Hybrid Rule)',
    'Case 5\n(Hybrid + AI)'
]

# ==========================================
# 3. 평가지표 계산 (정확도, F1, 오점등, 오소등)
# ==========================================
accuracies, f1_scores = [], []
false_positives, false_negatives = [], []

for pred in preds:
    accuracies.append(accuracy_score(y_true, pred) * 100)
    f1_scores.append(f1_score(y_true, pred) * 100)
    
    cm = confusion_matrix(y_true, pred, labels=[0, 1])
    false_positives.append(cm[0][1])  # 오점등 (FP)
    false_negatives.append(cm[1][0])  # 오소등 (FN)

# ==========================================
# 4. 성능 비교 그래프 시각화 (5개 Case)
# ==========================================
plt.figure(figsize=(16, 6))
plt.style.use("seaborn-v0_8-whitegrid" if "seaborn-v0_8-whitegrid" in plt.style.available else "default")

# (그래프 1) 전체 정확도 및 F1-Score 비교 막대 그래프
plt.subplot(1, 2, 1)
x = np.arange(len(case_labels))
width = 0.35

rects1 = plt.bar(x - width/2, accuracies, width, label='Accuracy (%)', color='#2b5c8f')
rects2 = plt.bar(x + width/2, f1_scores, width, label='F1-Score (%)', color='#46a079')

plt.ylabel('Score (%)', fontsize=12)
plt.title('1. System Accuracy & F1-Score Comparison (5 Cases)', fontsize=14, fontweight='bold')
plt.xticks(x, case_labels, fontsize=9)
plt.ylim(0, 115)
plt.legend(loc='lower right')

# 막대 상단 수치 표시
for rect in rects1 + rects2:
    height = rect.get_height()
    plt.annotate(f'{height:.1f}%',
                xy=(rect.get_x() + rect.get_width() / 2, height),
                xytext=(0, 3), textcoords="offset points",
                ha='center', va='bottom', fontsize=8, fontweight='bold')

# (그래프 2) 오작동 횟수 비교 누적 막대 그래프
plt.subplot(1, 2, 2)
plt.bar(case_labels, false_positives, label='False Positive (Empty Room ON)', color='#e74c3c')
plt.bar(case_labels, false_negatives, bottom=false_positives, label='False Negative (Person Present OFF)', color='#e67e22')

plt.ylabel('Error Count (Times)', fontsize=12)
plt.title('2. System Failure Case Analysis (Lower is Better)', fontsize=14, fontweight='bold')
plt.ylim(0, 60)
plt.xticks(x, case_labels, fontsize=9)
plt.legend(loc='upper right')

# 누적 수치 표시
for i in range(len(case_labels)):
    total_err = false_positives[i] + false_negatives[i]
    plt.text(i, total_err + 0.5, f'Total: {total_err}', ha='center', va='bottom', fontweight='bold')

plt.tight_layout()
plt.savefig("project_performance_comparison.png", dpi=300)
print("💾 'project_performance_comparison.png' 저장 완료!")