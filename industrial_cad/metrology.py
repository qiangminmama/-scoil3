from __future__ import annotations

import json
import struct
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree


_PLY_TYPES = {
    "char": ("b", 1),
    "uchar": ("B", 1),
    "short": ("h", 2),
    "ushort": ("H", 2),
    "int": ("i", 4),
    "uint": ("I", 4),
    "float": ("f", 4),
    "double": ("d", 8),
}


@dataclass(frozen=True)
class DeviationReport:
    units: str
    threshold_mm: float
    reference_points: int
    candidate_points: int
    evaluated_reference_points: int
    evaluated_candidate_points: int
    rmse_mm: float
    mean_mm: float
    median_mm: float
    p95_mm: float
    max_mm: float
    reference_coverage_percent: float
    candidate_inlier_percent: float
    required_coverage_percent: float
    passed: bool
    alignment: str

    def write(self, path: str | Path) -> None:
        Path(path).write_text(
            json.dumps(asdict(self), ensure_ascii=False, indent=2),
            encoding="utf-8",
        )


def load_ply_xyz(path: str | Path) -> np.ndarray:
    path = Path(path)
    with path.open("rb") as stream:
        if stream.readline().strip() != b"ply":
            raise ValueError("Not a PLY file")
        encoding = None
        vertex_count = None
        properties: list[tuple[str, str]] = []
        current_element = None
        while True:
            line = stream.readline()
            if not line:
                raise ValueError("Incomplete PLY header")
            text = line.decode("ascii", errors="strict").strip()
            parts = text.split()
            if parts[:1] == ["format"]:
                encoding = parts[1]
            elif parts[:1] == ["element"]:
                current_element = parts[1]
                if current_element == "vertex":
                    vertex_count = int(parts[2])
            elif parts[:1] == ["property"] and current_element == "vertex":
                if parts[1] == "list":
                    raise ValueError("List properties are unsupported for vertices")
                properties.append((parts[2], parts[1]))
            elif text == "end_header":
                break

        if vertex_count is None or not {"x", "y", "z"}.issubset(
            name for name, _ in properties
        ):
            raise ValueError("PLY has no XYZ vertex element")
        if encoding == "ascii":
            rows = [
                stream.readline().decode("ascii").split()
                for _ in range(vertex_count)
            ]
            values = np.asarray(rows, dtype=np.float64)
        elif encoding in {"binary_little_endian", "binary_big_endian"}:
            endian = "<" if encoding == "binary_little_endian" else ">"
            try:
                layout = "".join(_PLY_TYPES[kind][0] for _, kind in properties)
            except KeyError as exc:
                raise ValueError(f"Unsupported PLY property type: {exc.args[0]}") from None
            record = struct.Struct(endian + layout)
            raw = stream.read(record.size * vertex_count)
            if len(raw) != record.size * vertex_count:
                raise ValueError("Incomplete PLY vertex data")
            values = np.asarray(
                [row for row in struct.iter_unpack(record.format, raw)],
                dtype=np.float64,
            )
        else:
            raise ValueError(f"Unsupported PLY format: {encoding}")

    index = {name: offset for offset, (name, _) in enumerate(properties)}
    points = values[:, [index["x"], index["y"], index["z"]]]
    if not np.isfinite(points).all():
        raise ValueError("PLY contains non-finite coordinates")
    return points


def voxel_downsample(points: np.ndarray, voxel_mm: float) -> np.ndarray:
    if voxel_mm <= 0:
        return points
    cells = np.floor(points / voxel_mm).astype(np.int64)
    _, indices = np.unique(cells, axis=0, return_index=True)
    return points[np.sort(indices)]


def rigid_icp(
    candidate: np.ndarray,
    reference: np.ndarray,
    *,
    iterations: int = 30,
    reject_mm: float | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    aligned = candidate.copy()
    transform = np.eye(4)
    tree = cKDTree(reference)
    for _ in range(iterations):
        distances, indices = tree.query(aligned, workers=-1)
        keep = np.ones(len(aligned), dtype=bool)
        if reject_mm is not None:
            keep &= distances <= reject_mm
        if keep.sum() < 3:
            raise ValueError("Too few ICP correspondences")
        source = aligned[keep]
        target = reference[indices[keep]]
        source_center = source.mean(axis=0)
        target_center = target.mean(axis=0)
        covariance = (source - source_center).T @ (target - target_center)
        u, _, vt = np.linalg.svd(covariance)
        rotation = vt.T @ u.T
        if np.linalg.det(rotation) < 0:
            vt[-1] *= -1
            rotation = vt.T @ u.T
        translation = target_center - rotation @ source_center
        aligned = aligned @ rotation.T + translation
        step = np.eye(4)
        step[:3, :3] = rotation
        step[:3, 3] = translation
        transform = step @ transform
        if np.linalg.norm(translation) < 1e-5 and np.linalg.norm(
            rotation - np.eye(3)
        ) < 1e-6:
            break
    return aligned, transform


def evaluate_deviation(
    reference: np.ndarray,
    candidate: np.ndarray,
    *,
    threshold_mm: float = 2.0,
    voxel_mm: float = 0.5,
    align: bool = False,
) -> DeviationReport:
    if len(reference) < 3 or len(candidate) < 3:
        raise ValueError("At least three points are required in each cloud")
    sampled_reference = voxel_downsample(reference, voxel_mm)
    sampled_candidate = voxel_downsample(candidate, voxel_mm)
    alignment = "none"
    if align:
        sampled_candidate, _ = rigid_icp(
            sampled_candidate,
            sampled_reference,
            reject_mm=max(10.0, threshold_mm * 5),
        )
        alignment = "rigid_icp"

    candidate_to_reference = cKDTree(sampled_reference).query(
        sampled_candidate, workers=-1
    )[0]
    reference_to_candidate = cKDTree(sampled_candidate).query(
        sampled_reference, workers=-1
    )[0]
    combined = np.concatenate((candidate_to_reference, reference_to_candidate))
    p95 = float(np.percentile(combined, 95))
    reference_coverage = float(
        np.mean(reference_to_candidate <= threshold_mm) * 100
    )
    candidate_inliers = float(
        np.mean(candidate_to_reference <= threshold_mm) * 100
    )
    return DeviationReport(
        units="mm",
        threshold_mm=threshold_mm,
        reference_points=len(reference),
        candidate_points=len(candidate),
        evaluated_reference_points=len(sampled_reference),
        evaluated_candidate_points=len(sampled_candidate),
        rmse_mm=float(np.sqrt(np.mean(combined**2))),
        mean_mm=float(np.mean(combined)),
        median_mm=float(np.median(combined)),
        p95_mm=p95,
        max_mm=float(np.max(combined)),
        reference_coverage_percent=reference_coverage,
        candidate_inlier_percent=candidate_inliers,
        required_coverage_percent=95.0,
        passed=(
            p95 <= threshold_mm
            and reference_coverage >= 95
            and candidate_inliers >= 95
        ),
        alignment=alignment,
    )
