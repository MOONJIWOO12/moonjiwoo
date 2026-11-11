import joblib
import os

def load_model(model_path='ai_model.pkl'):
    """저장된 머신러닝 모델 파일을 불러옵니다."""
    if os.path.exists(model_path):
        return joblib.load(model_path)
    else:
        return None

def predict_occupancy(model, features):
    """
    추출된 5차원 특징 벡터를 받아 재실 상태를 예측합니다.
    (모델이 없으면 PIR 센서만 의존하는 예외 모드로 작동)
    """
    if model is not None:
        # 모델 예측 (scikit-learn은 2차원 배열 형태의 입력을 원함)
        prediction = model.predict([features])
        return prediction[0]
    else:
        # 비상 모드: 모델이 없을 경우 PIR(첫번째 특징)이 1이면 켜지게 임시 조치
        return 1 if features[0] == 1.0 else 0