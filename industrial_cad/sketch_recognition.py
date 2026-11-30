import cv2
import numpy as np

from industrial_cad.sketch_models import (
    ExtrudeFeature,
    PocketFeature,
    Point2D,
    Profile,
    RevolveFeature,
    SketchAssessment,
    SketchDocument,
)


def _orientation(a, b, c) -> float:
    return (b.x - a.x) * (c.y - a.y) - (b.y - a.y) * (c.x - a.x)


def _on_segment(a, b, c, tolerance: float = 1e-7) -> bool:
    return (
        min(a.x, c.x) - tolerance <= b.x <= max(a.x, c.x) + tolerance
        and min(a.y, c.y) - tolerance <= b.y <= max(a.y, c.y) + tolerance
        and abs(_orientation(a, b, c)) <= tolerance
    )


def _segments_intersect(a, b, c, d) -> bool:
    o1, o2 = _orientation(a, b, c), _orientation(a, b, d)
    o3, o4 = _orientation(c, d, a), _orientation(c, d, b)
    if ((o1 > 0 > o2) or (o1 < 0 < o2)) and (
        (o3 > 0 > o4) or (o3 < 0 < o4)
    ):
        return True
    return (
        _on_segment(a, c, b)
        or _on_segment(a, d, b)
        or _on_segment(c, a, d)
        or _on_segment(c, b, d)
    )


def _profile_is_simple(points: list[Point2D]) -> bool:
    count = len(points)
    if count < 3:
        return False
    for index in range(count):
        a, b = points[index], points[(index + 1) % count]
        if a.x == b.x and a.y == b.y:
            return False
        for other in range(index + 1, count):
            if other in {index, (index + 1) % count}:
                continue
            if index == 0 and other == count - 1:
                continue
            c, d = points[other], points[(other + 1) % count]
            if _segments_intersect(a, b, c, d):
                return False
    return True


def _line_support(mask, start, end, band: int) -> float:
    sample = np.zeros_like(mask)
    cv2.line(sample, start, end, 255, max(1, band * 2 + 1))
    pixels = cv2.countNonZero(sample)
    return cv2.countNonZero(cv2.bitwise_and(mask, sample)) / max(1, pixels)


def _recover_rectangle(mask, x: int, y: int, w: int, h: int):
    band = max(2, round(min(w, h) * 0.012))
    inset = max(1, band)
    supports = [
        _line_support(mask, (x, y), (x + w - 1, y), band),
        _line_support(mask, (x, y + h - 1), (x + w - 1, y + h - 1), band),
        _line_support(mask, (x, y), (x, y + h - 1), band),
        _line_support(mask, (x + w - 1, y), (x + w - 1, y + h - 1), band),
    ]
    if min(supports) < 0.2 or sum(supports) / 4 < 0.25:
        return None
    return np.array(
        [
            [[x + inset, y + inset]],
            [[x + w - 1 - inset, y + inset]],
            [[x + w - 1 - inset, y + h - 1 - inset]],
            [[x + inset, y + h - 1 - inset]],
        ],
        dtype=np.int32,
    )


def _circle_profiles(image, scale, min_x, max_y, x, y, w, h) -> list[Profile]:
    minimum_radius = max(3, round(min(w, h) * 0.015))
    maximum_radius = max(minimum_radius + 1, round(min(w, h) * 0.08))
    edge_margin = max(2, round(min(w, h) * 0.012))
    circles = cv2.HoughCircles(
        image,
        cv2.HOUGH_GRADIENT,
        dp=1.2,
        minDist=max(12, round(min(w, h) * 0.1)),
        param1=100,
        param2=22,
        minRadius=minimum_radius,
        maxRadius=maximum_radius,
    )
    if circles is None:
        return []
    profiles = []
    for cx, cy, radius in np.round(circles[0]).astype(int):
        if not (
            x + radius + edge_margin < cx < x + w - radius - edge_margin
            and y + radius + edge_margin < cy < y + h - radius - edge_margin
        ):
            continue
        points = [
            Point2D(
                x=round((cx + radius * np.cos(angle) - min_x) * scale, 4),
                y=round((max_y - cy - radius * np.sin(angle)) * scale, 4),
            )
            for angle in np.linspace(0, 2 * np.pi, 32, endpoint=False)
        ]
        profiles.append(
            Profile(
                id=f"profile_hole_{len(profiles) + 1}",
                role="hole",
                points=points,
            )
        )
        if len(profiles) == 20:
            break
    return profiles


def _points(contour, scale: float, min_x: int, max_y: int) -> list[Point2D]:
    perimeter = cv2.arcLength(contour, True)
    polygon = cv2.approxPolyDP(contour, max(1.2, perimeter * 0.0025), True)
    return [
        Point2D(
            x=round((float(point[0][0]) - min_x) * scale, 4),
            y=round((max_y - float(point[0][1])) * scale, 4),
        )
        for point in polygon
    ]


def classify_sketch(image_bytes: bytes) -> tuple[np.ndarray, SketchAssessment]:
    image = cv2.imdecode(np.frombuffer(image_bytes, np.uint8), cv2.IMREAD_GRAYSCALE)
    if image is None:
        raise ValueError("无法读取草图图片")
    if min(image.shape) < 128:
        raise ValueError("草图分辨率过低，短边至少需要128像素")

    blurred = cv2.GaussianBlur(image, (3, 3), 0)
    _, dark = cv2.threshold(
        blurred, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU
    )
    foreground_ratio = cv2.countNonZero(dark) / dark.size
    if foreground_ratio > 0.45:
        dark = cv2.bitwise_not(dark)
        foreground_ratio = cv2.countNonZero(dark) / dark.size
    contours, _ = cv2.findContours(dark, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
    _, _, stats, _ = cv2.connectedComponentsWithStats(dark, 8)
    significant = sum(
        row[cv2.CC_STAT_AREA] >= max(12, dark.size * 0.00002)
        for row in stats[1:]
    )
    contour_density = len(contours) / max(1, dark.size / 100_000)

    reasons = [
        f"前景线条占比 {foreground_ratio:.1%}",
        f"检测到 {significant} 个显著线条区域",
    ]
    if (
        foreground_ratio >= 0.14
        and (significant >= 20 or contour_density >= 35)
    ) or (significant >= 35 and len(contours) >= 80):
        return image, SketchAssessment(
            document_type="assembly_engineering_drawing",
            generation_level="L0",
            confidence=min(0.95, 0.68 + foreground_ratio),
            reasons=reasons + ["内部线条密集且相互遮挡，符合总成工程图特征"],
            unresolved=[
                "缺少深度或俯视图",
                "无法从单视图确定零部件边界和装配关系",
                "不能生成制造级特征树",
            ],
        )
    if foreground_ratio < 0.002 or foreground_ratio > 0.35:
        return image, SketchAssessment(
            document_type="unsupported",
            generation_level="L0",
            confidence=0.85,
            reasons=reasons,
            unresolved=["图片不符合可识别的工程轮廓输入"],
        )
    return image, SketchAssessment(
        document_type="single_part_profile",
        generation_level="L2",
        confidence=max(0.55, min(0.94, 0.96 - foreground_ratio)),
        reasons=reasons + ["线条复杂度符合单零件轮廓候选"],
    )


def create_envelope_document(
    image_bytes: bytes, width_mm: float, height_mm: float, depth_mm: float
) -> SketchDocument:
    _, assessment = classify_sketch(image_bytes)
    if min(width_mm, height_mm, depth_mm) <= 0:
        raise ValueError("安装包络的宽、高、深必须大于0")
    profile = Profile(
        id="profile_envelope",
        role="outer",
        points=[
            Point2D(x=0, y=0),
            Point2D(x=width_mm, y=0),
            Point2D(x=width_mm, y=height_mm),
            Point2D(x=0, y=height_mm),
        ],
    )
    assessment.generation_level = "L0"
    assessment.unresolved = list(dict.fromkeys(
        assessment.unresolved
        + ["包络深度来自人工输入", "内部结构、安装孔和装配关系未建模"]
    ))
    return SketchDocument(
        profiles=[profile],
        features=[ExtrudeFeature(distance=depth_mm, profile_ids=[profile.id])],
        assumptions=[
            f"按人工确认尺寸生成 {width_mm:g} × {height_mm:g} × {depth_mm:g} mm 安装包络",
            "该模型仅用于空间布局和初步碰撞预留，不可用于制造",
        ],
        confidence=assessment.confidence,
        assessment=assessment,
    )


def recognize_sketch(
    image_bytes: bytes,
    width_mm: float,
    depth_mm: float,
    operation: str = "extrude",
    pocket_depth_mm: float | None = None,
) -> SketchDocument:
    if operation not in {"extrude", "revolve"}:
        raise ValueError("不支持的建模方式")
    if pocket_depth_mm is not None and not 0 < pocket_depth_mm < depth_mm:
        raise ValueError("局部切除深度必须大于0且小于拉伸厚度")
    image, assessment = classify_sketch(image_bytes)
    if assessment.document_type == "assembly_engineering_drawing":
        raise ValueError(
            "检测到总成工程图或高密度内部结构，不能按单零件轮廓拉伸。"
            "请选择“安装包络 L0”并输入宽、高、深，或补充单零件多视图和尺寸。"
        )
    if assessment.document_type == "unsupported":
        raise ValueError("图片不符合可识别的单零件轮廓输入")

    blurred = cv2.GaussianBlur(image, (3, 3), 0)
    _, dark = cv2.threshold(
        blurred, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU
    )
    foreground_ratio = cv2.countNonZero(dark) / dark.size
    if foreground_ratio > 0.45:
        dark = cv2.bitwise_not(dark)
        foreground_ratio = cv2.countNonZero(dark) / dark.size
    if foreground_ratio < 0.002 or foreground_ratio > 0.35:
        raise ValueError("图片不像单零件轮廓草图，请使用干净背景和清晰闭合轮廓")

    kernel = np.ones((3, 3), np.uint8)
    mask = cv2.morphologyEx(dark, cv2.MORPH_CLOSE, kernel, iterations=2)
    contours, hierarchy = cv2.findContours(
        mask, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE
    )
    if hierarchy is None:
        raise ValueError("没有识别到闭合轮廓")

    image_area = image.shape[0] * image.shape[1]
    # Engineering drawings contain many disconnected line groups (views,
    # dimensions, annotations). A part outline should be one dominant component.
    _, _, stats, _ = cv2.connectedComponentsWithStats(mask, 8)
    foreground_components = [
        row for row in stats[1:]
        if row[cv2.CC_STAT_AREA] >= max(12, image_area * 0.00002)
    ]
    if len(foreground_components) > 18:
        raise ValueError(
            "检测到大量分散线条，图片更像工程图或多视图图纸；请裁剪出单个零件的一个正投影视图"
        )

    top_level = [
        index for index, contour in enumerate(contours)
        if hierarchy[0][index][3] == -1
        and abs(cv2.contourArea(contour)) >= 0.05 * image_area
    ]
    top_level.sort(key=lambda index: abs(cv2.contourArea(contours[index])), reverse=True)
    if (
        len(top_level) > 1
        and abs(cv2.contourArea(contours[top_level[1]]))
        >= abs(cv2.contourArea(contours[top_level[0]])) * 0.25
    ):
        raise ValueError(
            "检测到多个同等级轮廓，图片更像多视图工程图；请只保留一个正投影视图"
        )

    candidates = [
        index for index, contour in enumerate(contours)
        if 0.02 * image_area <= abs(cv2.contourArea(contour)) <= 0.9 * image_area
    ]
    if not candidates:
        raise ValueError("没有识别到足够大的零件外轮廓")
    outer_index = max(candidates, key=lambda index: abs(cv2.contourArea(contours[index])))
    first_child = hierarchy[0][outer_index][2]
    if (
        first_child != -1
        and abs(cv2.contourArea(contours[first_child]))
        >= abs(cv2.contourArea(contours[outer_index])) * 0.7
    ):
        # Closed outlines drawn with a pen have two boundaries; use the inner one.
        outer_index = first_child
    outer = contours[outer_index]
    x, y, w, h = cv2.boundingRect(outer)
    if w < 20 or h < 20:
        raise ValueError("识别到的轮廓尺寸过小")
    if w * h > image_area * 0.88:
        raise ValueError("外轮廓几乎覆盖整张图片，无法可靠区分零件边界与图框")

    # Dense drawings contain many unrelated nested contours and are not single-part sketches.
    nested = []
    stack = [(hierarchy[0][outer_index][2], 1)]
    while stack:
        index, depth = stack.pop()
        while index != -1:
            child = hierarchy[0][index][2]
            area = abs(cv2.contourArea(contours[index]))
            if child == -1 and depth >= 2 and area >= 0.0005 * image_area:
                nested.append(index)
            if child != -1:
                stack.append((child, depth + 1))
            index = hierarchy[0][index][0]
    if len(nested) > 40:
        raise ValueError("检测到复杂工程图；请裁剪出单个零件的一个正投影视图")

    # Dimension lines and text typically create many disconnected components
    # outside the dominant outline. A few detached strokes are tolerated.
    outside_components = [
        row for row in foreground_components
        if not (
            x <= row[cv2.CC_STAT_LEFT] <= x + w
            and y <= row[cv2.CC_STAT_TOP] <= y + h
        )
    ]
    if len(outside_components) > 12:
        raise ValueError(
            "检测到尺寸标注或工程图注释；请上传仅包含零件轮廓的裁剪图"
        )

    scale = width_mm / w
    outer_points = _points(outer, scale, x, y + h)
    recovered_rectangle = False
    if not _profile_is_simple(outer_points):
        rectangle = _recover_rectangle(mask, x, y, w, h)
        if rectangle is None:
            raise ValueError(
                "识别轮廓存在自交、重叠或内部线干扰，无法形成有效CAD实体；"
                "请隐藏尺寸线、中心线和隐藏线后重试"
            )
        outer = rectangle
        outer_points = _points(outer, scale, x, y + h)
        recovered_rectangle = True
    profiles = [
        Profile(id="profile_outer", role="outer", points=outer_points)
    ]
    if recovered_rectangle:
        profiles.extend(_circle_profiles(image, scale, x, y + h, x, y, w, h))
    else:
        outer_area = abs(cv2.contourArea(outer))
        for number, index in enumerate(nested, 1):
            area = abs(cv2.contourArea(contours[index]))
            if area < outer_area * 0.001 or area > outer_area * 0.45:
                continue
            points = _points(contours[index], scale, x, y + h)
            if len(points) >= 3:
                profiles.append(
                    Profile(id=f"profile_hole_{number}", role="hole", points=points)
                )

    point_count = sum(len(profile.points) for profile in profiles)
    confidence = max(
        0.35,
        min(
            assessment.confidence,
            0.92 - max(0, point_count - 80) / 800,
        ),
    )
    if recovered_rectangle:
        confidence = min(confidence, 0.78)
    assumptions = [
        f"以识别到的外轮廓宽度作为 {width_mm:g} mm 定标基准",
    ]
    if recovered_rectangle:
        assumptions.append("检测到内部工程线干扰，外轮廓按四条完整边恢复为矩形")
    if operation == "revolve":
        if len(profiles) != 1:
            raise ValueError("旋转体草图暂不接受内部闭合轮廓，请只保留轴向剖面外轮廓")
        features = [
            RevolveFeature(profile_ids=[profiles[0].id])
        ]
        assumptions.append("以识别轮廓左边界作为旋转轴，旋转 360 度")
    else:
        hole_ids = [profile.id for profile in profiles if profile.role == "hole"]
        features = [
            ExtrudeFeature(distance=depth_mm, profile_ids=[profiles[0].id])
        ]
        assumptions.append(f"未从图片读取厚度，按输入值 {depth_mm:g} mm 拉伸")
        if hole_ids:
            cut_depth = pocket_depth_mm or depth_mm
            features.append(PocketFeature(depth=cut_depth, profile_ids=hole_ids))
            assumptions.append(
                f"内部闭合轮廓按深度 {cut_depth:g} mm {'局部切除' if pocket_depth_mm else '贯穿切除'}"
            )
    return SketchDocument(
        profiles=profiles,
        features=features,
        assumptions=assumptions,
        confidence=confidence,
        assessment=assessment,
    )
