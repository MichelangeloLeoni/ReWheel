"""Module defining the EvaluationParams dataclass"""
from dataclasses import dataclass
import numpy as np

@dataclass
class EvaluationParams:
    """
    Stores the context variables of the evaluation phase.

    When an evaluation needs to be performed, an instance of this
    class containing all the already computed parameters is created.
    This object is then passed to the necessary metrics-comptuing
    functions, that will automatically use what is needed.

    Attributes
    ----------
    output_vector : np.ndarray or None, default=None
        Output vector obtained from forward propagation.
    target_vector : np.ndarray or None, default=None
        Vector containing the targets of the provided examples.
    predicted_classes : np.ndarray or None, default=None
        Contains the class labels predicted by the network when classifying.
        It is derived from output_vector.
    true_classes : np.ndarray or None, default=None
        Contains the target class labels of the examples.
        It is derived from target_vector.
    multilabel : bool or None, default=None
        True when the network task is multi-label classification.
        False for binary classification or multi-class classification.
    n_classes : int or None, default=None
        Dimension of the classes space.
        For example: n_classes=2 for binary classification.
    """
    output_vector: np.ndarray | None = None
    target_vector: np.ndarray | None = None
    predicted_classes: np.ndarray | None = None
    true_classes: np.ndarray | None = None
    multilabel: bool | None = None
    n_classes: int | None = None
