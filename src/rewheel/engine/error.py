"""Module containing functions to compute errors and losses."""
import numpy as np

def compute_error(
        output_vectors: list[np.ndarray],
        target_vector: np.ndarray
        ) -> np.ndarray:
    """
    Compute the residual error of a neural network prediction.

    The residual error is defined as the difference between the
    target vector and the predicted output.

    Parameters
    ----------
    output_vectors : list of np.ndarray or np.ndarray
        Output vector of each layer in the neural network.
    target_vector : np.ndarray
        Vector containing the target values for the training examples.

    Returns
    -------
    np.ndarray
        Residual error.
    """
    # Automatically select the last output vector if a list is provided
    prediction = (
        output_vectors[-1]
        if isinstance(output_vectors, (list, tuple))
        else output_vectors
    )

    return target_vector - prediction
