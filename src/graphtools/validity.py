"""Shared validation helpers used by the package."""

#--------------------------------------------------
#EXECUTION AND INPUT VALIDATION
#--------------------------------------------------
from ._validity.execution import (
    _graph_device,
    _floating_dtype,
    _validate_size,
    _class_probabilities,
)

from ._validity.flow_matching import _validate_endpoints, _validate_training_graph
