"""Module containing utilities functions for neural network evaluation."""
from __future__ import annotations
from typing import TYPE_CHECKING
import numpy as np
from .wrappers import (
    metric_compatibility,
    loss_functions,
    classification_metrics
)

# NeuralNetwork is only imported during type checking and
# ignored during runtime, preventing circular imports while
# allowing type hinting
if TYPE_CHECKING:
    from ...engine.nn_sim import NeuralNetwork

def get_task_type(
        network: "NeuralNetwork"
        ) -> str:
    """
    Determines the classification type of the neural network
    based on its output layer configuration.

    Parameters
    ----------
    network : NeuralNetwork
        The neural network instance to evaluate.

    Returns
    -------
    str
        A string representing the classification type:
        - 'MC' for multi-class classification (softmax output)
        - 'B' for binary classification (sigmoid output with 1 output unit)
        - 'ML' for multi-label classification (sigmoid output with more than 1 output unit)
        - 'R' for regression (linear or ReLU output)
    
    Raises
    ------
    ValueError
        If the output configuration of the network is unsupported.
    """
    output_units = network.architecture.layers[-1]
    out_act = network.architecture.act_funcs[-1]

    if out_act == 'SOFTMAX':
        return 'MC'

    if out_act == 'SIGMOID':
        return 'B' if output_units == 1 else 'ML'

    if out_act in ('LINEAR', 'RELU'):
        return 'R'

    raise ValueError(
        "Unsupported output configuration."
    )

def transform_classes(
        output_vector: np.ndarray,
        target_vector: np.ndarray,
        threshold: float,
        class_type: str
        ) -> tuple[np.ndarray, np.ndarray]:
    """
    Transforms the output and target vectors into predicted and true classes
    based on the classification type and threshold.

    Parameters
    ----------
    output_vector : np.ndarray
        The output vector from the neural network.
    target_vector : np.ndarray
        The target vector containing the true labels.
    threshold : float
        The threshold for binary and multi-label classification.
    class_type : str
        The classification type ('MC', 'B', 'ML').
    
    Returns
    -------
    tuple[np.ndarray, np.ndarray]
        A tuple containing the predicted classes and true classes.
    
    Raises
    ------
    ValueError
        If an unsupported classification type is provided.
    """
    if class_type == 'MC':
        predicted_classes = np.argmax(output_vector, axis=0)
        true_classes = np.argmax(target_vector, axis=0)

    elif class_type == 'B':
        predicted_classes = (
            output_vector >= threshold
        ).astype(int).ravel()
        true_classes = target_vector.astype(int).ravel()

    elif class_type == 'ML':
        predicted_classes = (
            output_vector >= threshold
        ).astype(int)
        true_classes = target_vector.astype(int)

    else:
        raise ValueError(
            f"Unsupported classification type: {class_type}"
        )

    return predicted_classes, true_classes

def check_metrics(
        metrics: tuple[str, ...],
        network: "NeuralNetwork"
        ) -> None:
    """
    Validates the provided metrics against the neural network's classification type.
    
    Parameters
    ----------
    metrics : tuple[str, ...]
        A tuple of metric names to validate.
    network : NeuralNetwork
        The neural network instance to evaluate.

    Returns
    -------
    None    
    
    Raises
    ------
    ValueError
        If any of the provided metrics are unsupported or incompatible
        with the network's classification type.
    """
    # Normalize metrics
    if isinstance(metrics, str):
        metrics = (metrics,)

    # Convert to uppercase and remove duplicates
    metrics = tuple(dict.fromkeys(
        metric.upper() for metric in metrics
    ))

    # Check for unsupported metrics
    invalid_metrics = [
        metric for metric in metrics
        if metric not in loss_functions and metric not in classification_metrics
    ]
    if invalid_metrics:
        raise ValueError(
            f"Unsupported metrics: {invalid_metrics}"
        )

    # Get task type of the network
    class_type = get_task_type(
        network=network
    )

    # Check metrics compatibility
    incompatible_metrics = [
        metric for metric in metrics
        if class_type not in metric_compatibility[metric]
    ]
    if incompatible_metrics:
        raise ValueError(
            f"Metrics {incompatible_metrics} are not "
            f"compatible with classification type '{class_type}'."
        )
