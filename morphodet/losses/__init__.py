"""Loss functions, Hungarian matcher, box utilities, and pretrained teacher distillation."""

from morphodet.losses.aux_o2m import DenseO2MAuxHead
from morphodet.losses.box_ops import (
    box_area,
    box_cxcywh_to_xyxy,
    box_iou,
    box_xyxy_to_cxcywh,
    generalized_box_iou,
)
from morphodet.losses.criterion import MorphoDetCriterion
from morphodet.losses.distillation import (
    BaseFrozenTeacher,
    DINOv2Teacher,
    DINOv3Teacher,
    FrozenTeacherDistiller,
    HuggingFaceTeacher,
    PretrainedBackboneTeacher,
    SyntheticTeacher,
    TimmTeacher,
    build_teacher,
)
from morphodet.losses.jepa import MorphoJEPARegenerator
from morphodet.losses.matcher import HungarianMatcher

__all__ = [
    "box_area",
    "box_cxcywh_to_xyxy",
    "box_xyxy_to_cxcywh",
    "box_iou",
    "generalized_box_iou",
    "HungarianMatcher",
    "MorphoDetCriterion",
    "DenseO2MAuxHead",
    "MorphoJEPARegenerator",
    "BaseFrozenTeacher",
    "DINOv2Teacher",
    "DINOv3Teacher",
    "HuggingFaceTeacher",
    "TimmTeacher",
    "FrozenTeacherDistiller",
    "PretrainedBackboneTeacher",
    "SyntheticTeacher",
    "build_teacher",
]
