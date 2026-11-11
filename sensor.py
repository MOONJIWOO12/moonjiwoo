from gpiozero import DigitalInputDevice, Button
import serial

PIR_PIN = 27
SW_ONOFF_PIN = 17
SW_LABEL_PIN = 22

pir_sensor = DigitalInputDevice(PIR_PIN, pull_up=False)
sw_onoff = Button(SW_ONOFF_PIN, pull_up=True)
sw_label = Button(SW_LABEL_PIN, pull_up=True)

def read_sensors(radar_serial):
    pir_val = 1 if pir_sensor.value else 0
    onoff_val = 1 if sw_onoff.is_pressed else 0
    label_val = 1 if sw_label.is_pressed else 0

    radar_motion_val = 0
    radar_still_val = 0



    if radar_serial and radar_serial.in_waiting >= 23:
        try:
            raw_data = radar_serial.read(radar_serial.in_waiting)
            header_idx = raw_data.find(b"\xf4\xf3\xf2\xf1")
            if header_idx != -1 and len(raw_data) >= header_idx + 20:
                frame = raw_data[header_idx : header_idx + 23]
                radar_motion_val = int(frame[11])
                radar_still_val = int(frame[14])
                
                # 📌 [여기에 추가] 레이더 원시 데이터가 잘 들어오는지 실시간 출력 확인
                print(f"👉 [원시 데이터 확인] 동적(Motion): {radar_motion_val}, 정적(Still): {radar_still_val}")
                
        except Exception as e:
            print(f"[수신 오류] 레이더 파싱 실패: {e}")

    return pir_val, radar_motion_val, radar_still_val, onoff_val, label_val