import time
import serial
from gpiozero import OutputDevice

# 이전에 만든 모듈들 불러오기
from sensor import read_sensors
from preprocessing import extract_features
from model import load_model, predict_occupancy

# 릴레이 모듈 제어 핀 (배선도 기준 GPIO 23)
RELAY_PIN = 23
relay = OutputDevice(RELAY_PIN, initial_value=False)

def control_relay(is_occupied):
    """판단 결과에 따라 릴레이(조명)를 제어합니다."""
    if is_occupied == 1:
        relay.on()
        print("  └─ [제어] 💡 조명 ON")
    else:
        relay.off()
        print("  └─ [제어] 🌑 조명 OFF")

def main():
    print("🚀 지능형 융합 센서 재실 감지 시스템 가동")
    
    ai_model = load_model('ai_model.pkl')
    if ai_model is None:
        print("❌ [경고] 'ai_model.pkl' 파일이 없습니다. 비상 모드(PIR)로 구동됩니다.")

    try:
        radar_serial = serial.Serial('/dev/ttyAMA0', 256000, timeout=1)
    except Exception as e:
        print(f"❌ [오류] 레이더 연결 실패: {e}")
        radar_serial = None

    print("\n🔄 실시간 제어 루프 돌입 (종료: Ctrl+C)\n")
    
    loop_count = 0
    try:
        while True:
            loop_count += 1
            
            # 1. 수신
            pir, motion, still, _, _ = read_sensors(radar_serial)
            # 2. 전처리
            features = extract_features(pir, motion, still)
            # 3. 인공지능 추론
            is_occupied = predict_occupancy(ai_model, features)
            
            # 4. 제어
            status_text = "💡 사람(1)" if is_occupied == 1 else "🌑 빈 방(0)"
            print(f"[{loop_count}회] 특징:{[round(f,1) for f in features]} ➔ AI 판단: {status_text}")
            control_relay(is_occupied)
            
            time.sleep(0.2)
            
    except KeyboardInterrupt:
        print("\n🛑 시스템 종료.")
    finally:
        relay.off()
        if radar_serial: radar_serial.close()

if __name__ == "__main__":
    main()