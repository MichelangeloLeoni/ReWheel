"""Module containing wrapper functions for evaluation metrics."""
from ..classes import EvaluationParams
from .loss import (
    compute_categorical_cross_entropy,
    compute_hmse,
    compute_binary_cross_entropy
)
from .classification_metrics import (
    compute_accuracy,
    compute_confusion_matrix
)

def cce(
        params: EvaluationParams
        ) -> float:
    """
    Computes the categorical cross-entropy loss.
    
    Parameters
    ----------
    params : EvaluationParams
        An instance of EvaluationParams containing necessary data.
        
    Returns
    -------
    float
        The computed categorical cross-entropy loss.
    """
    return compute_categorical_cross_entropy(
        output_vectors=params.output_vector,
        target_vector=params.target_vector
    )

def bce(
        params: EvaluationParams
        ) -> float:
    """
    Computes the binary cross-entropy loss.
    
    Parameters
    ----------
    params : EvaluationParams
        An instance of EvaluationParams containing necessary data.
        
    Returns
    -------
    float
        The computed binary cross-entropy loss.
    """
    return compute_binary_cross_entropy(
        output_vectors=params.output_vector,
        target_vector=params.target_vector
    )

def hmse(
        params: EvaluationParams
        ) -> float:
    """
    Computes the half mean square error loss.
    
    Parameters
    ----------
    params : EvaluationParams
        An instance of EvaluationParams containing necessary data.
        
    Returns
    -------
    float
        The computed half mean square error loss.
    """
    return compute_hmse(
        output_vectors=params.output_vector,
        target_vector=params.target_vector
    )

def acc(
        params: EvaluationParams
        ) -> float:
    """
    Computes the accuracy.
    
    Parameters
    ----------
    params : EvaluationParams
        An instance of EvaluationParams containing necessary data.
        
    Returns
    -------
    float
        The computed accuracy.
    """
    return compute_accuracy(
        predicted_classes=params.predicted_classes,
        true_classes=params.true_classes,
        multilabel=params.multilabel
    )

def cm(
        params: EvaluationParams
        ) -> float:
    """
    Computes the confusion matrix.
    
    Parameters
    ----------
    params : EvaluationParams
        An instance of EvaluationParams containing necessary data.
        
    Returns
    -------
    float
        The computed confusion matrix.
    """
    return compute_confusion_matrix(
        predicted_classes=params.predicted_classes,
        true_classes=params.true_classes,
        n_classes=params.n_classes,
        multilabel=params.multilabel
    )

# Suppported loss functions dict
loss_functions = {
    'HMSE': hmse,
    'BCE': bce,
    'CCE': cce
}

# Supported classification metrics dict
classification_metrics = {
    'ACC': acc,
    'CM': cm
}

# Supported metrics compatibility dict
metric_compatibility = {
    'HMSE': ('B', 'ML', 'MC', 'R'),
    'BCE': ('B', 'ML'),
    'CCE': ('MC',),
    'ACC': ('B', 'ML', 'MC'),
    'CM': ('B', 'ML', 'MC')
}
