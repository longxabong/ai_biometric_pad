# capture_and_send_to_api.py
import cv2
import tempfile
import requests
import argparse
import os
import time
import sys

def parse_api_response(resp):
    """
    Xử lý response từ API:
    - Nếu JSON và có key 'label' => dùng label.
    - Nếu plain text 'real' / 'spoof' => dùng trực tiếp.
    - Nếu plain text số ('1','2','0') => map sang label theo quy tắc:
        - '2' -> 'spoof'
        - '0' -> 'real'
        - '1' -> 'real'   (theo mong muốn bạn đề cập: 1 là real, 2 là spoof)
      Nếu cần thay mapping, chỉnh phần này.
    Trả về (label_str) hoặc None nếu không parse được.
    """
    try:
        # first try: JSON
        j = resp.json()
        if isinstance(j, dict):
            if "label" in j:
                lbl = str(j["label"]).lower()
                if lbl in ("real","spoof"):
                    return lbl
    except Exception:
        pass

    # next: try plain text
    txt = resp.text.strip()
    if not txt:
        return None
    txt_low = txt.lower()
    if txt_low in ("real","spoof"):
        return txt_low

    # try numeric mapping
    if txt.isdigit():
        n = int(txt)
        # mapping rules:
        # prefer user expectation: 1 -> real, 2 -> spoof
        if n == 2:
            return "spoof"
        if n == 0:
            return "real"
        if n == 1:
            return "real"
        # fallback: if other numbers, map >1 => spoof else real
        return "spoof" if n > 1 else "real"

    # if nothing matched
    return None

def send_image_to_api(api_url: str, image_path: str, timeout: int = 10):
    try:
        with open(image_path, "rb") as f:
            files = {"file": f}
            resp = requests.post(f"{api_url.rstrip('/')}/predict/face", files=files, timeout=timeout)
        return resp
    except Exception as e:
        return None

def capture_and_send(api_url: str, cam_index: int = 0, show_window: bool = True):
    # Open camera (Windows uses CAP_DSHOW to avoid warning)
    cap = cv2.VideoCapture(cam_index, cv2.CAP_DSHOW) if os.name == "nt" else cv2.VideoCapture(cam_index)
    if not cap.isOpened():
        print("Không mở được webcam. Thử đổi --cam (ví dụ --cam 1).")
        return

    print("Webcam mở. Nhấn [SPACE] để chụp & gửi ảnh tới API; nhấn [q] để thoát.")
    last_label = None
    while True:
        ret, frame = cap.read()
        if not ret:
            print("Không đọc được frame từ webcam.")
            break

        # overlay guidance and last result
        display = frame.copy()
        cv2.putText(display, "Space = capture & send | q = quit", (10,30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (200,200,200), 2)

        if last_label is not None:
            lbl = last_label
            color = (0,200,0) if lbl == "real" else (0,0,255)
            cv2.putText(display, lbl.upper(), (10,70), cv2.FONT_HERSHEY_SIMPLEX, 1.1, color, 3)

        if show_window:
            cv2.imshow("Live - press SPACE to capture", display)
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break
        if key == 32:  # space pressed
            # save captured frame to temp file
            with tempfile.NamedTemporaryFile(suffix=".jpg", delete=False) as tmp:
                tmp_path = tmp.name
                cv2.imwrite(tmp_path, frame)

            print(f"[{time.strftime('%H:%M:%S')}] Đã chụp ảnh -> gửi tới {api_url}/predict/face ...")
            resp = send_image_to_api(api_url, tmp_path, timeout=15)
            if resp is None:
                print("Lỗi kết nối tới API (request exception). Kiểm tra api_url hoặc network.")
                last_label = "ERROR"
            else:
                try:
                    if resp.status_code == 200:
                        label = parse_api_response(resp)
                        if label is None:
                            print("Lỗi khi parse response: không hiểu nội dung trả về.")
                            # show raw response for debugging
                            print("Raw response text:", repr(resp.text[:200]))
                            last_label = "PARSE_ERR"
                        else:
                            print(f"[PAD] {label}")
                            last_label = label
                    else:
                        print(f"API trả lỗi {resp.status_code}: {resp.text}")
                        last_label = f"API_ERR_{resp.status_code}"
                except Exception as e:
                    print("Lỗi khi parse response:", e)
                    last_label = "PARSE_ERR"

            # show capture result briefly
            overlay = frame.copy()
            lbl = last_label if last_label is not None else "?"
            color = (0,200,0) if lbl == "real" else (0,0,255)
            cv2.putText(overlay, str(lbl).upper(), (10,70), cv2.FONT_HERSHEY_SIMPLEX, 1.1, color, 3)
            if show_window:
                cv2.imshow("Captured - result", overlay)
                cv2.waitKey(1500)
            try:
                os.remove(tmp_path)
            except:
                pass

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--api", type=str, default="http://127.0.0.1:8081", help="Base URL of PAD API (e.g. http://127.0.0.1:8081)")
    p.add_argument("--cam", type=int, default=0, help="Webcam index")
    args = p.parse_args()
    capture_and_send(args.api, cam_index=args.cam)
