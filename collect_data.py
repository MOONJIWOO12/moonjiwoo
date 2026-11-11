import csv
import os
import time
import serial

from preprocessing import extract_features
from sensor import read_sensors, sw_onoff, sw_label

is_collecting = False
current_label = 0

def toggle_collecting():
    global is_collecting
    is_collecting = not is_collecting
    state = "ON" if is_collecting else "OFF"
    print(f"\n▶️ [시스템] 데이터 수집 상태 변경: {state}")

def toggle_label():
    global current_label
    current_label = 1 if current_label == 0 else 0
    state = "💡 [1: 사람 있음]" if current_label == 1 else "🌑 [0: 빈 방]"
    print(f"\n🔘 [라벨] 정답이 변경되었습니다: {state}")

sw_onoff.when_pressed = toggle_collecting
sw_label.when_pressed = toggle_label

def main():
    csv_filename = "sensor_dataset.csv"
    file_exists = os.path.exists(csv_filename)
    csv_file = open(csv_filename, mode="a", newline="", encoding="utf-8")
    writer = csv.writer(csv_file)

    if not file_exists:
        writer.writerow(["pir", "motion_mean", "motion_std", "still_mean", "still_std", "label"])
        csv_file.flush()

    try:
        radar_serial = serial.Serial('/dev/ttyAMA0', 256000, timeout=1)
    except Exception as e:
        print(f"[경고] 레이더 시리얼 포트 연결 실패: {e}")
        radar_serial = None

    print("==================================================")
    print("📊 AI 실측 데이터 수집 모드 시작 (수집 정지 중)")
    
    count = 0
    buffer_count = 0
    try:
        while True:
            pir, motion, still, _, _ = read_sensors(radar_serial)
            features = extract_features(pir, motion, still)
            buffer_count += 1

            if is_collecting:
                if buffer_count > 5:
                    count += 1
                    row = features + [current_label]
                    writer.writerow(row)
                    csv_file.flush()
                    print(f"[{count}개 저장] 특징:{[round(f,1) for f in features]} ➔ 정답: {current_label}")
            time.sleep(0.5)

    except KeyboardInterrupt:
        print("\n🛑 데이터 수집 완료.")
    finally:
        csv_file.close()
        if radar_serial: radar_serial.close()

if __name__ == "__main__":
    main()