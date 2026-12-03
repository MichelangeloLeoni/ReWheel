"""Module defining the Metrics dataclass."""
from dataclasses import dataclass
import numpy as np

@dataclass
class Metrics:
    """
    Stores training and validation metrics.

    Attributes
    ----------
    training : dict[str, list[float | np.ndarray]] or None, default=None
        Metrics computed on the training dataset.
        Keys are metric names and values are lists containing the corresponding
        values.
    validation : dict[str, list[float | np.ndarray]] or None, default=None
        Metrics computed on the validation dataset.
        Has the same structure as training.
    """
    training: dict[str, list[float | np.ndarray]] | None = None
    validation: dict[str, list[float | np.ndarray]] | None = None

    def record(
            self,
            computed_metrics: dict[str, float | np.ndarray],
            validation: bool = False
            ) -> None:
        """
        Records passed computed metrics into the respective attributes.
    
        Parameters
        ----------
        computed_metrics : dict[str, float | np.ndarray]
            Contains computed metrics mapped to their names.
        validation : bool, default=False
            If True, records the values in validation. Otherwise,
            records them in training.
    
        Returns
        -------
        None
        """
        dataset= (
            self.validation
            if validation
            else self.training
        )

        for name, value in computed_metrics.items():
            dataset.setdefault(name, []).append(value)
