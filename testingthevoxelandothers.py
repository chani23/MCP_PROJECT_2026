"""저장된 LiDAR CSV 점군을 crop, voxel, outlier filter 순서로 후처리해 시각화한다."""

import argparse
import csv
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy.spatial import cKDTree


# 후처리와 3D 표시에는 최소한 xyz 좌표 컬럼이 필요하다.
REQUIRED_COLUMNS = ("x_cm", "y_cm", "z_cm")


def parse_args() -> argparse.Namespace:
    """명령행 옵션을 읽고 필터 파라미터가 유효한지 확인한다."""
    parser = argparse.ArgumentParser(
        description="Visualize crop, voxel, and statistical outlier filtering for saved LiDAR CSV files."
    )
    parser.add_argument("--input", default="scan.csv", help="Input CSV path from python_final.py.")

    # 축별 crop 범위다. None이면 해당 방향의 하한/상한을 적용하지 않는다.
    parser.add_argument("--x-min", type=float, default=None)
    parser.add_argument("--x-max", type=float, default=None)
    parser.add_argument("--y-min", type=float, default=None)
    parser.add_argument("--y-max", type=float, default=None)
    parser.add_argument("--z-min", type=float, default=1.0)
    parser.add_argument("--z-max", type=float, default=30.0)

    # voxel 크기와 이웃 개수는 점군 밀도와 노이즈 제거 강도를 결정한다.
    parser.add_argument("--voxel-size", type=float, default=1.0, help="Voxel size in cm.")
    parser.add_argument("--neighbors", type=int, default=15, help="Neighbor count for statistical outlier removal.")
    parser.add_argument("--std-ratio", type=float, default=2.0, help="Outlier threshold as mean + ratio * std.")
    parser.add_argument("--point-size", type=float, default=5.0, help="3D scatter point size.")

    args = parser.parse_args()
    if args.voxel_size <= 0:
        parser.error("--voxel-size must be greater than 0")
    if args.neighbors <= 0:
        parser.error("--neighbors must be greater than 0")
    if args.std_ratio < 0:
        parser.error("--std-ratio must be 0 or greater")
    if args.point_size <= 0:
        parser.error("--point-size must be greater than 0")
    return args


def load_numeric_csv(path: Path) -> dict[str, np.ndarray]:
    """CSV를 읽어 숫자 배열 dict로 변환하고, xyz가 잘못된 행은 건너뛴다."""
    if not path.exists():
        raise ValueError(f"Input CSV does not exist: {path}")

    with path.open(newline="") as f:
        reader = csv.DictReader(f)
        if not reader.fieldnames:
            raise ValueError("Input CSV has no header row.")

        missing = [name for name in REQUIRED_COLUMNS if name not in reader.fieldnames]
        if missing:
            raise ValueError(f"Input CSV is missing required columns: {', '.join(missing)}")

        values: dict[str, list[float]] = {name: [] for name in reader.fieldnames}
        skipped_rows = 0

        for row in reader:
            try:
                required = [float(row[name]) for name in REQUIRED_COLUMNS]
            except (TypeError, ValueError):
                skipped_rows += 1
                continue

            # xyz가 NaN/inf이면 좌표 계산과 KDTree에서 문제가 생기므로 행 전체를 제외한다.
            if not np.all(np.isfinite(required)):
                skipped_rows += 1
                continue

            # 필수 xyz 외의 컬럼은 숫자로 바꿀 수 없으면 NaN으로 보존한다.
            for name in reader.fieldnames:
                try:
                    values[name].append(float(row[name]))
                except (TypeError, ValueError):
                    values[name].append(np.nan)

    data = {name: np.asarray(column, dtype=float) for name, column in values.items()}
    if len(data["x_cm"]) == 0:
        raise ValueError("Input CSV has no valid xyz rows.")
    if skipped_rows:
        print(f"skipped invalid rows: {skipped_rows}")
    return data


def row_count(data: dict[str, np.ndarray]) -> int:
    """점군 dict에 들어 있는 행 개수를 반환한다."""
    return len(data["x_cm"])


def xyz(data: dict[str, np.ndarray]) -> np.ndarray:
    """x/y/z 컬럼을 KDTree와 scatter plot에서 쓰기 쉬운 Nx3 배열로 묶는다."""
    return np.column_stack((data["x_cm"], data["y_cm"], data["z_cm"]))


def select_rows(data: dict[str, np.ndarray], mask: np.ndarray) -> dict[str, np.ndarray]:
    """같은 mask를 모든 컬럼에 적용해 행 단위로 필터링한다."""
    return {name: column[mask] for name, column in data.items()}


def crop_box(data: dict[str, np.ndarray], args: argparse.Namespace) -> dict[str, np.ndarray]:
    """사용자가 지정한 x/y/z 직육면체 범위 안의 점만 남긴다."""
    mask = np.ones(row_count(data), dtype=bool)

    bounds = (
        ("x_cm", args.x_min, args.x_max),
        ("y_cm", args.y_min, args.y_max),
        ("z_cm", args.z_min, args.z_max),
    )
    for name, lower, upper in bounds:
        if lower is not None:
            mask &= data[name] >= lower
        if upper is not None:
            mask &= data[name] <= upper

    return select_rows(data, mask)


def voxel_downsample(data: dict[str, np.ndarray], voxel_size: float) -> dict[str, np.ndarray]:
    """같은 voxel 칸에 들어간 여러 점을 평균내 점군 개수를 줄인다."""
    if row_count(data) == 0:
        return data

    # 각 점의 xyz 좌표를 voxel_size로 나눠 정수 voxel index를 만든다.
    voxel_index = np.floor(xyz(data) / voxel_size).astype(np.int64)
    _, inverse = np.unique(voxel_index, axis=0, return_inverse=True)
    counts = np.bincount(inverse).astype(float)

    # xyz뿐 아니라 strength, radius 등 다른 숫자 컬럼도 같은 voxel 기준으로 평균낸다.
    downsampled = {}
    for name, column in data.items():
        sums = np.bincount(inverse, weights=column)
        downsampled[name] = sums / counts
    return downsampled


def remove_statistical_outliers(
    data: dict[str, np.ndarray],
    neighbors: int,
    std_ratio: float,
) -> dict[str, np.ndarray]:
    """주변 이웃까지의 평균 거리가 큰 점을 통계적 outlier로 제거한다."""
    count = row_count(data)
    if count <= 2:
        return data

    # 자기 자신까지 포함해서 k개를 조회하므로 실제 이웃 수보다 1 크게 잡는다.
    k = min(neighbors + 1, count)
    distances, _ = cKDTree(xyz(data)).query(xyz(data), k=k)
    if distances.ndim == 1:
        return data

    # 평균 이웃 거리가 전체 평균 + std_ratio * 표준편차보다 크면 고립점으로 판단한다.
    mean_neighbor_distance = distances[:, 1:].mean(axis=1)
    threshold = mean_neighbor_distance.mean() + std_ratio * mean_neighbor_distance.std()
    return select_rows(data, mean_neighbor_distance <= threshold)


def axis_limits(data: dict[str, np.ndarray]) -> tuple[tuple[float, float], tuple[float, float], tuple[float, float], float | None]:
    """원본 데이터 범위와 D_cm 정보를 이용해 3D plot 축 범위를 계산한다."""
    coords = xyz(data)
    d_axis = None
    if "D_cm" in data and len(data["D_cm"]) > 0:
        finite_d = data["D_cm"][np.isfinite(data["D_cm"]) & (data["D_cm"] > 0)]
        if len(finite_d) > 0:
            d_axis = float(np.median(finite_d))

    # python_final.py가 저장한 D_cm이 있으면 스캔 프로그램과 비슷한 기준 좌표계를 사용한다.
    if d_axis is not None:
        xy_limit = d_axis * 0.5
        z_limit = max(45.0, float(np.nanmax(coords[:, 2])) * 1.05)
        return (-xy_limit, xy_limit), (-xy_limit, xy_limit), (0.0, z_limit), d_axis

    # D_cm이 없는 CSV라면 실제 점군의 유한한 좌표 범위에서 축을 자동 계산한다.
    finite = coords[np.all(np.isfinite(coords), axis=1)]
    if len(finite) == 0:
        return (-1.0, 1.0), (-1.0, 1.0), (0.0, 1.0), None

    max_xy = max(np.max(np.abs(finite[:, 0])), np.max(np.abs(finite[:, 1])), 1.0)
    z_min = min(float(np.min(finite[:, 2])), 0.0)
    z_max = max(float(np.max(finite[:, 2])), 1.0)
    z_pad = max((z_max - z_min) * 0.05, 0.5)
    return (-max_xy * 1.05, max_xy * 1.05), (-max_xy * 1.05, max_xy * 1.05), (z_min - z_pad, z_max + z_pad), None


def configure_axis(
    ax,
    title: str,
    xlim: tuple[float, float],
    ylim: tuple[float, float],
    zlim: tuple[float, float],
    d_axis: float | None,
) -> None:
    """3D plot의 축, 라벨, 기준 마커를 공통 형식으로 설정한다."""
    ax.set_title(title)
    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)
    ax.set_zlim(*zlim)
    ax.set_box_aspect((xlim[1] - xlim[0], ylim[1] - ylim[0], zlim[1] - zlim[0]))
    ax.view_init(elev=24, azim=-55)
    ax.grid(True, alpha=0.3)
    ax.set_xlabel("x [cm]")
    ax.set_ylabel("y [cm]")
    ax.set_zlabel("z [cm]")

    # 회전축과 LiDAR 위치를 함께 표시하면 필터링 결과가 물체 기준으로 잘 놓였는지 확인하기 쉽다.
    ax.scatter([0], [0], [0], c="black", marker="+", s=180, linewidths=2, label="Rotation axis")
    if d_axis is not None:
        lidar_x = -d_axis
        ax.scatter([lidar_x], [0], [0], c="blue", marker="s", s=70, label=f"TF Mini (D={d_axis:.1f} cm)")
        ax.plot([lidar_x, 0], [0, 0], [0, 0], "b", alpha=0.3, linewidth=1)


def plot_filtered(raw: dict[str, np.ndarray], filtered: dict[str, np.ndarray], point_size: float) -> None:
    """필터링이 끝난 점군을 3D scatter plot으로 보여준다."""
    xlim, ylim, zlim, d_axis = axis_limits(raw)

    plt.ion()
    fig = plt.figure(figsize=(9.5, 7.5))
    ax = fig.add_subplot(111, projection="3d")

    configure_axis(
        ax,
        f"Filtered point cloud ({row_count(filtered)} points)",
        xlim,
        ylim,
        zlim,
        d_axis,
    )

    if row_count(filtered) > 0:
        filtered_xyz = xyz(filtered)
        ax.scatter(
            filtered_xyz[:, 0],
            filtered_xyz[:, 1],
            filtered_xyz[:, 2],
            s=point_size,
            c="red",
            alpha=0.75,
            depthshade=False,
            label="Filtered points",
        )

    ax.legend(loc="upper right", fontsize=8)
    fig.tight_layout()
    fig.canvas.draw_idle()

    # 파일 출력용 Agg backend에서는 block loop가 의미 없으므로 show 후 바로 끝낸다.
    if plt.get_backend().lower() == "agg":
        plt.show()
        return

    plt.show(block=False)
    while plt.fignum_exists(fig.number):
        plt.pause(0.05)


def main() -> int:
    """CSV 로드부터 crop, voxel, outlier 제거, 시각화까지 전체 파이프라인을 실행한다."""
    args = parse_args()

    try:
        raw = load_numeric_csv(Path(args.input))
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    # 점군 후처리 순서: 관심 영역 crop -> voxel 평균 다운샘플 -> 고립 outlier 제거
    cropped = crop_box(raw, args)
    downsampled = voxel_downsample(cropped, args.voxel_size)
    filtered = remove_statistical_outliers(downsampled, args.neighbors, args.std_ratio)

    print(f"raw: {row_count(raw)}")
    print(f"after crop: {row_count(cropped)}")
    print(f"after voxel: {row_count(downsampled)}")
    print(f"after outlier: {row_count(filtered)}")

    plot_filtered(raw, filtered, args.point_size)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
