from typing import Any, Literal

from pydantic import BaseModel, Field, model_validator


class BracketParameters(BaseModel):
    template: Literal["angle_bracket"] = "angle_bracket"
    units: Literal["mm"] = "mm"
    part_number: str = Field(default="BRK-001", min_length=1, max_length=64)
    material: str = Field(default="Q235B", min_length=1, max_length=64)
    base_length: float = Field(default=120, gt=20, le=2000)
    base_width: float = Field(default=80, gt=20, le=2000)
    base_thickness: float = Field(default=8, ge=1, le=100)
    vertical_height: float = Field(default=90, gt=10, le=2000)
    vertical_thickness: float = Field(default=8, ge=1, le=100)
    hole_diameter: float = Field(default=10, gt=0, le=200)
    hole_count: Literal[2, 4] = 4
    hole_edge_distance: float = Field(default=15, gt=0, le=500)
    inside_radius: float = Field(default=10, ge=0, le=200)

    @model_validator(mode="after")
    def validate_geometry(self):
        radius = self.hole_diameter / 2
        clearance = self.hole_edge_distance - radius
        if clearance < max(2.0, self.base_thickness * 0.5):
            raise ValueError("Hole edge clearance is too small for the selected thickness")
        if self.hole_edge_distance * 2 >= self.base_length:
            raise ValueError("Hole edge distance leaves no spacing along the base length")
        if self.hole_count == 4 and self.hole_edge_distance * 2 >= self.base_width:
            raise ValueError("Hole edge distance leaves no spacing along the base width")
        if self.vertical_thickness >= self.base_width:
            raise ValueError("Vertical plate thickness must be smaller than base width")
        if self.inside_radius + self.vertical_thickness >= self.base_width:
            raise ValueError("Inside radius does not fit on the base")
        return self


class QualityCheck(BaseModel):
    code: str
    status: Literal["passed", "warning", "failed"]
    message: str


class CadManifest(BaseModel):
    id: str
    status: Literal["completed"]
    template: str
    part_number: str
    material: str
    units: str
    volume_mm3: float
    bounding_box_mm: list[float]
    solid_count: int
    checks: list[QualityCheck]
    files: dict[str, str]


class DesignInstruction(BaseModel):
    instruction: str = Field(min_length=2, max_length=2000)


class FeatureOperation(BaseModel):
    feature_id: Literal[
        "part_properties",
        "base_sketch",
        "base_extrude",
        "vertical_sketch",
        "vertical_extrude",
        "hole_pattern",
        "inside_fillet",
    ]
    parameter: Literal[
        "part_number",
        "material",
        "base_length",
        "base_width",
        "base_thickness",
        "vertical_height",
        "vertical_thickness",
        "hole_diameter",
        "hole_count",
        "hole_edge_distance",
        "inside_radius",
    ]
    previous: Any
    value: Any


class FeatureNode(BaseModel):
    id: str
    type: Literal["properties", "sketch", "extrude", "pattern", "fillet"]
    name: str
    status: Literal["active", "suppressed"] = "active"
    parameters: dict[str, Any]


def feature_tree(parameters: BracketParameters) -> list[FeatureNode]:
    return [
        FeatureNode(
            id="part_properties",
            type="properties",
            name="零件属性",
            parameters={
                "part_number": parameters.part_number,
                "material": parameters.material,
            },
        ),
        FeatureNode(
            id="base_sketch",
            type="sketch",
            name="底板草图",
            parameters={
                "length": parameters.base_length,
                "width": parameters.base_width,
            },
        ),
        FeatureNode(
            id="base_extrude",
            type="extrude",
            name="底板拉伸",
            parameters={"distance": parameters.base_thickness},
        ),
        FeatureNode(
            id="vertical_sketch",
            type="sketch",
            name="立板草图",
            parameters={
                "length": parameters.base_length,
                "height": parameters.vertical_height,
            },
        ),
        FeatureNode(
            id="vertical_extrude",
            type="extrude",
            name="立板拉伸",
            parameters={"distance": parameters.vertical_thickness},
        ),
        FeatureNode(
            id="hole_pattern",
            type="pattern",
            name="安装孔阵列",
            parameters={
                "diameter": parameters.hole_diameter,
                "count": parameters.hole_count,
                "edge_distance": parameters.hole_edge_distance,
            },
        ),
        FeatureNode(
            id="inside_fillet",
            type="fillet",
            name="内侧圆角",
            status="active" if parameters.inside_radius > 0 else "suppressed",
            parameters={"radius": parameters.inside_radius},
        ),
    ]


PARAMETER_FEATURES = {
    "part_number": "part_properties",
    "material": "part_properties",
    "base_length": "base_sketch",
    "base_width": "base_sketch",
    "base_thickness": "base_extrude",
    "vertical_height": "vertical_sketch",
    "vertical_thickness": "vertical_extrude",
    "hole_diameter": "hole_pattern",
    "hole_count": "hole_pattern",
    "hole_edge_distance": "hole_pattern",
    "inside_radius": "inside_fillet",
}


class ModelEdit(BaseModel):
    parameters: BracketParameters
    operations: list[FeatureOperation] = Field(min_length=1, max_length=20)
    summary: str = Field(min_length=1, max_length=500)
    assumptions: list[str] = Field(default_factory=list, max_length=10)

    def validate_against(self, current: BracketParameters):
        before = current.model_dump()
        after = self.parameters.model_dump()
        changed = {
            key: value for key, value in after.items()
            if key in PARAMETER_FEATURES and before[key] != value
        }
        operated = {operation.parameter: operation for operation in self.operations}
        if set(changed) != set(operated):
            raise ValueError("Model operations do not match the changed CAD parameters")
        for key, value in changed.items():
            operation = operated[key]
            if operation.feature_id != PARAMETER_FEATURES[key]:
                raise ValueError(f"Parameter {key} targets the wrong feature")
            if operation.previous != before[key] or operation.value != value:
                raise ValueError(f"Operation values for {key} do not match the design state")


class DesignSession(BaseModel):
    id: str
    version: int
    parameters: BracketParameters
    feature_tree: list[FeatureNode]
    operations: list[FeatureOperation] = Field(default_factory=list)
    manifest: CadManifest | None = None
    summary: str
    assumptions: list[str] = Field(default_factory=list)

