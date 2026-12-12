from actionrec.models.base import FUSIONS, Fusion
from actionrec.models.classifier import VideoClassifier
from actionrec.registry import import_submodules

import_submodules("actionrec.models.fusions")

__all__ = ["FUSIONS", "Fusion", "VideoClassifier"]
