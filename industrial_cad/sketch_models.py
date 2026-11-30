from typing import Annotated, Literal, Union

from pydantic import BaseModel, Field, model_validator


class SketchAssessment(BaseModel):
    document_type: Literal[
        "single_part_profile",
        "single_part_engineering_drawing",
        "assembly_engineering_drawing",
        "unsupported",
    ]
    generation_level: Literal["L0", "L2"]
    confidence: float = Field(ge=0, le=1)
    reasons: list[str] = Field(default_factory=list)
    unresolved: list[str] = Field(default_factory=list)


class Point2D(BaseModel):
    x: float
    y: float


class Profile(BaseModel):
    id: str
    role: Literal["outer", "hole"]
    points: list[Point2D] = Field(min_length=3, max_length=2000)


class ExtrudeFeature(BaseModel):
    id: str = "extrude_1"
    type: Literal["extrude"] = "extrude"
    distance: float = Field(gt=0, le=2000)
    profile_ids: list[str] = Field(min_length=1)


class RevolveFeature(BaseModel):
    id: str = "revolve_1"
    type: Literal["revolve"] = "revolve"
    angle: float = Field(default=360, gt=0, le=360)
    profile_ids: list[str] = Field(min_length=1, max_length=1)


class PocketFeature(BaseModel):
    id: str = "pocket_1"
    type: Literal["pocket"] = "pocket"
    depth: float = Field(gt=0, le=2000)
    profile_ids: list[str] = Field(min_length=1)


SketchFeature = Annotated[
    Union[ExtrudeFeature, RevolveFeature, PocketFeature],
    Field(discriminator="type"),
]


class SketchDocument(BaseModel):
    schema_version: Literal["1.0"] = "1.0"
    units: Literal["mm"] = "mm"
    source_type: Literal["raster_sketch"] = "raster_sketch"
    profiles: list[Profile] = Field(min_length=1)
    features: list[SketchFeature] = Field(min_length=1)
    assumptions: list[str] = Field(default_factory=list)
    confidence: float = Field(ge=0, le=1)
    assessment: SketchAssessment | None = None

    @model_validator(mode="after")
    def validate_references(self):
        profile_ids = {profile.id for profile in self.profiles}
        if len(profile_ids) != len(self.profiles):
            raise ValueError("Profile identifiers must be unique")
        for feature in self.features:
            if not set(feature.profile_ids) <= profile_ids:
                raise ValueError("Feature references an unknown profile")
        if self.features[0].type not in {"extrude", "revolve"}:
            raise ValueError("The first feature must create the base solid")
        if sum(profile.role == "outer" for profile in self.profiles) != 1:
            raise ValueError("The first version requires exactly one outer profile")
        return self


class SketchGenerationResult(BaseModel):
    document: SketchDocument
    manifest: dict
