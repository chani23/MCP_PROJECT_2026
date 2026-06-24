"""Arduino/TFmini LiDAR scan data를 실시간으로 읽고 3D 점군으로 시각화한다."""

import argparse
import csv
import threading
import time
from collections import deque
from pathlib import Path

import numpy as np
import serial

# Matplotlib 기본 단축키와 이 프로그램의 조작 키(s, q)가 충돌하지 않도록
# pyplot을 import하기 전에 기본 save/quit keymap에서 s, q를 제거한다.
import matplotlib

matplotlib.rcParams["keymap.save"] = [k for k in matplotlib.rcParams["keymap.save"] if k != "s"]
matplotlib.rcParams["keymap.quit"] = [k for k in matplotlib.rcParams["keymap.quit"] if k != "q"]
import matplotlib.pyplot as plt


# LiDAR 거리값을 좌표로 바꿀 때 사용하는 실측 보정값이다.
tf_to_motor = 5.3  # TFmini 센서와 모터/회전 기준점 사이의 거리 보정값[cm]
h = 1.1  # 물체 좌표계 원점 기준 LiDAR 높이 보정값[cm]


class LidarClient:
    """Arduino가 serial로 보내는 LiDAR 스캔 값을 백그라운드에서 계속 읽는다."""

    def __init__(self, port: str, baud: int = 115200, maxlen: int = 200000):
        # Arduino가 연결된 serial 포트를 열고, 보드 리셋 후 출력이 안정될 때까지 기다린다.
        self.ser = serial.Serial(port, baud, timeout=1.0)
        time.sleep(2.0)
        self.ser.reset_input_buffer()

        # points에는 유효한 측정값만 누적하고, scan_events에는 Arduino가 보낸 이벤트 문자열을 저장한다.
        self.points = deque(maxlen=maxlen)
        self.scan_events = deque(maxlen=32)
        self._running = True

        # Matplotlib UI가 멈추지 않도록 serial 읽기는 별도 daemon thread에서 수행한다.
        self._thread = threading.Thread(target=self._reader, daemon=True)
        self._thread.start()

    def _reader(self) -> None:
        """Serial에서 한 줄씩 읽어 이벤트 줄과 측정 데이터 줄을 구분한다."""
        while self._running:
            try:
                raw = self.ser.readline()
                if not raw:
                    continue
                line = raw.decode("utf-8", errors="ignore").strip()
            except Exception:
                continue

            if not line:
                continue

            # Arduino가 '#'로 시작하는 줄을 보내면 스캔 상태 이벤트로 취급한다.
            if line.startswith("#"):
                tag = line.lstrip("#").strip()
                self.scan_events.append(tag)
                print(f"[EVENT] {tag}")
                continue

            # 현재 Arduino 형식: tilt_deg, pan_deg, distance_cm, strength
            # 이전 Arduino 형식: angle_deg, distance_cm, strength
            parts = line.split(",")
            try:
                if len(parts) == 4:
                    tilt = float(parts[0])
                    pan = float(parts[1])
                    dist = float(parts[2])
                    strength = float(parts[3])
                elif len(parts) == 3:
                    tilt = 0.0
                    pan = float(parts[0])
                    dist = float(parts[1])
                    strength = float(parts[2])
                else:
                    continue
            except ValueError:
                continue

            # 너무 멀거나 신호 세기가 낮은 값은 TFmini 노이즈로 보고 버린다.
            if dist <= 0 or dist > 1200 or strength < 20:
                continue

            print(f"tilt={tilt:5.1f} pan={pan:6.1f} dist={dist:5.1f} strength={strength:5.0f}")
            self.points.append((tilt, pan, dist, strength))

    def send(self, cmd: str) -> None:
        """Arduino로 줄바꿈이 포함된 명령을 보낸다."""
        self.ser.write((cmd + "\n").encode("utf-8"))

    def clear(self) -> None:
        """현재까지 누적된 점군만 비우고 serial reader는 계속 유지한다."""
        self.points.clear()

    def close(self) -> None:
        """Reader thread와 serial 포트를 정리한다."""
        self._running = False
        self._thread.join(timeout=1.0)
        self.ser.close()


def scan_to_object_xyz(
    tilt_deg: np.ndarray,
    pan_deg: np.ndarray,
    dist_cm: np.ndarray,
    d_axis_cm: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """LiDAR의 tilt/pan/distance 측정값을 물체 기준 3D 좌표로 변환한다."""
    tilt_rad = np.deg2rad(tilt_deg)
    pan_rad = np.deg2rad(pan_deg)

    # tilt가 있는 상태에서 실제 수평면에 투영되는 거리만 반지름 계산에 사용한다.
    horizontal_dist = (dist_cm + tf_to_motor) * np.cos(tilt_rad)
    radius = d_axis_cm - horizontal_dist

    # 회전 테이블의 pan 각도를 이용해 수평 반지름을 x-y 평면 좌표로 펼친다.
    x = radius * np.cos(pan_rad)
    y = -radius * np.sin(pan_rad)

    # tilt 각도에서 생기는 수직 성분에 LiDAR 장착 높이 보정값을 더한다.
    z = h + (dist_cm + tf_to_motor) * np.sin(tilt_rad)
    return x, y, z, radius


def filter_points(
    points: np.ndarray,
    d_axis_cm: float,
    r_min_cm: float = 0.2,
    r_max_cm: float | None = None,
) -> np.ndarray:
    """회전축 기준 반지름이 지정 범위 안에 있는 점만 남긴다."""
    if r_max_cm is None:
        r_max_cm = d_axis_cm

    # 원본 point 배열 구조: tilt, pan, distance, strength
    tilt = points[:, 0]
    dist = points[:, 2]
    _, _, _, r = scan_to_object_xyz(tilt, points[:, 1], dist, d_axis_cm)

    mask = (r > r_min_cm) & (r < r_max_cm)
    return points[mask]


def save_csv(points: list[tuple[float, float, float, float]], path: Path, d_axis_cm: float) -> None:
    """누적된 원본 측정값과 변환된 3D 좌표를 CSV 파일로 저장한다."""
    if not points:
        print("No points to save.")
        return

    arr = np.array(points)
    tilt = arr[:, 0]
    pan = arr[:, 1]
    dist = arr[:, 2]
    strength = arr[:, 3]

    # 저장 시점에 다시 좌표 변환을 수행해 원본값과 xyz 결과를 한 파일에 함께 남긴다.
    x, y, z, radius = scan_to_object_xyz(tilt, pan, dist, d_axis_cm)

    with open(path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["tilt_deg", "pan_deg", "distance_cm", "strength", "x_cm", "y_cm", "z_cm", "radius_cm", "D_cm"])
        for i in range(len(arr)):
            writer.writerow([
                f"{tilt[i]:.3f}",
                f"{pan[i]:.3f}",
                f"{dist[i]:.2f}",
                f"{strength[i]:.0f}",
                f"{x[i]:.3f}",
                f"{y[i]:.3f}",
                f"{z[i]:.3f}",
                f"{radius[i]:.3f}",
                f"{d_axis_cm:.2f}",
            ])

    print(f"Saved {len(arr)} points -> {path}")


def main() -> None:
    """Serial 연결, 실시간 3D 시각화, 종료 시 CSV 저장까지 실행한다."""
    parser = argparse.ArgumentParser(description="Turntable 3D LIDAR scanner")
    parser.add_argument("--port", default="/dev/ttyACM0", help="Serial port (e.g. /dev/ttyACM0 or /dev/ttyUSB0)")
    parser.add_argument("--baud", type=int, default=115200)
    parser.add_argument("--d", type=float, default=39.5, help="Distance from TFmini to rotation axis [cm]")
    # d 값 보정 기록: 45 -> 35.5 -> 45 -> 39 -> 29.5 -> 30 -> 38.5
    parser.add_argument("--tilt-max", type=float, default=70.0, help="Maximum tilt angle used for z-axis scaling [deg]")
    parser.add_argument("--out", default="scan.csv")
    args = parser.parse_args()

    client = LidarClient(args.port, args.baud)

    # 실시간 점군을 갱신하기 위해 interactive mode로 3D plot을 만든다.
    plt.ion()
    fig = plt.figure(figsize=(9.5, 7.5))
    ax = fig.add_subplot(111, projection="3d")
    empty = np.empty(0)
    scatter = ax.scatter(empty, empty, empty, s=5, c="red", alpha=0.75, depthshade=False, label="Object surface")

    # 원점(회전축)과 LiDAR 위치를 기준 마커로 표시해 점군의 위치 감각을 잡는다.
    ax.scatter([0], [0], [0], c="black", marker="+", s=180, linewidths=2, label="Rotation axis (object origin)")
    lidar_x = -args.d
    ax.scatter([lidar_x], [0], [0], c="blue", marker="s", s=70, label=f"TF Mini LiDAR (D={args.d:.1f} cm)")
    ax.plot([lidar_x, 0], [0, 0], [0, 0], "b", alpha=0.3, linewidth=1)

    # x/y는 회전축 주변만 보이게 제한하고, z는 실험 환경에 맞춰 고정 범위를 사용한다.
    axis_limit = args.d * 0.5
    tilt_limit_rad = np.deg2rad(min(abs(args.tilt_max), 85.0))
    # z_limit = max(args.d * 1.2, args.d * np.tan(tilt_limit_rad) * 1.1)
    z_limit = 45.0
    ax.set_xlim(-axis_limit, axis_limit)
    ax.set_ylim(-axis_limit, axis_limit)
    ax.set_zlim(0, z_limit)
    ax.set_box_aspect((axis_limit * 2, axis_limit * 2, z_limit))
    ax.view_init(elev=24, azim=-55)
    ax.grid(True, alpha=0.3)
    ax.set_xlabel("x [cm]")
    ax.set_ylabel("y [cm]")
    ax.set_zlabel("z [cm]")
    ax.set_title(
        f"Turntable 3D scan (LiDAR fixed, object rotating, D={args.d:.1f} cm)\n"
        "s: start 3D | h: halt | c: clear | q: quit & save"
    )
    ax.legend(loc="upper right", fontsize=9)

    status_text = ax.text2D(
        0.02,
        0.98,
        "",
        transform=ax.transAxes,
        va="top",
        ha="left",
        fontsize=10,
        bbox=dict(boxstyle="round", facecolor="white", alpha=0.8),
    )

    def on_key(event):
        """키보드 입력을 Arduino 명령이나 화면 제어 동작으로 연결한다."""
        if event.key == "s":
            client.send("s")  # Arduino에 3D 스캔 시작 명령 전송
        elif event.key == "h":
            client.send("H")  # Arduino에 스캔 정지 명령 전송
        elif event.key == "c":
            client.clear()
        elif event.key == "q":
            plt.close(fig)

    fig.canvas.mpl_connect("key_press_event", on_key)

    try:
        # Figure가 열려 있는 동안 새 점군을 주기적으로 읽어 scatter 데이터를 갱신한다.
        while plt.fignum_exists(fig.number):
            if client.points:
                arr = np.array(client.points)
                filtered = filter_points(arr, args.d)
                if len(filtered) > 0:
                    x, y, z, _ = scan_to_object_xyz(filtered[:, 0], filtered[:, 1], filtered[:, 2], args.d)
                    scatter._offsets3d = (x, y, z)
                else:
                    scatter._offsets3d = (empty, empty, empty)
                status_text.set_text(f"raw: {len(arr)} valid: {len(filtered)}")
                fig.canvas.draw_idle()
            else:
                scatter._offsets3d = (empty, empty, empty)
                status_text.set_text("raw: 0 valid: 0")
                fig.canvas.draw_idle()
            plt.pause(0.05)
    finally:
        # 창을 닫거나 예외가 발생해도 현재까지 받은 데이터는 저장하고 포트를 닫는다.
        save_csv(list(client.points), Path(args.out), args.d)
        client.close()


if __name__ == "__main__":
    main()
