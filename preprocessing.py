from collections import deque
import numpy as np

# 시계열 특징 추출을 위한 5초(5칸) 버퍼
BUFFER_SIZE = 5
radar_motion_buffer = deque(maxlen=BUFFER_SIZE)
radar_still_buffer = deque(maxlen=BUFFER_SIZE)

def extract_features(pir_val, motion_val, still_val):
    """원시 데이터를 슬라이딩 윈도우에 누적하여 5차원 특징(Feature)을 도출합니다."""
    radar_motion_buffer.append(motion_val)
    radar_still_buffer.append(still_val)
    
    motion_mean = float(np.mean(radar_motion_buffer))
    
    if len(radar_motion_buffer) > 1:
        motion_std = float(np.std(radar_motion_buffer))
        still_std = float(np.std(radar_still_buffer))
    else:
        motion_std = 0.0
        still_std = 0.0
        
    still_mean = float(np.mean(radar_still_buffer))
    
    # 반환 차원: [PIR, 동적평균, 동적표준편차, 정적평균, 정적표준편차]
    return [float(pir_val), motion_mean, motion_std, still_mean, still_std]