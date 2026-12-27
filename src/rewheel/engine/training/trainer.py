"""Module containing the class responsible for training the neural network."""
from typing import TYPE_CHECKING
from collections import deque
from contextlib import nullcontext
from datetime import datetime
import numpy as np
from rich.live import Live
from rich.console import Group
from rich.text import Text

from rewheel.engine.classes import update_params
from ..classes import TrainingLog
from ..utils import initialize_weights
from .steps import (
    propagate,
    propagate_valid,
    update_weights,
    update_mini_batches
)
from .stopping import StoppingManager
from ..classes import Metrics
from ..hr_names import hr_dict

# NeuralNetwork is only imported during type checking and
# ignored during runtime, preventing circular imports while
# allowing type hinting
if TYPE_CHECKING:
    from ..nn_sim import NeuralNetwork

class Trainer:
    """
    Coordinates the training process of a neural network.

    The Trainer initializes the network weights, manages the training
    loop, performs weight updates, and monitors the configured stopping
    criteria.

    Parameters
    ----------
    neural_network : NeuralNetwork
        Neural network to be trained.
    metrics : tuple[str, ...]
        A tuple containing the names of the metrics to compute during
        training and validation.
    init_weights : bool, default=True
        Whether to initialize the network weights. If False, the network
        weights must have been previously initialized.
    verbose : bool, default=True
        If True display training progress in real time.

    Attributes
    ----------
    nn : NeuralNetwork
        Neural network being trained.
    metrics : tuple[str, ...]
        Names of the metrics to compute during training and validation.
    verbose : bool
        Whether to display training progress in real time.
    initial_eta : float
        Initial configured learning rate eta.
    training_log : TrainingLog
        Log containing training metrics, validation metrics (if enabled),
        initialization information, and stopping information.
    _progress_logs : deque
        Buffer retaining the ten most recent training progress messages.

    Raises
    ------
    ValueError
        If init_weights is False and network weights have not been
        previously initialized.
    """
    def __init__(
            self,
            neural_network: "NeuralNetwork",
            metrics: tuple[str, ...],
            init_weights: bool = True,
            verbose: bool = True
            ):
        self.nn = neural_network
        self.metrics = metrics
        self.verbose = verbose
        self.initial_eta = self.nn.update_params.eta

        # Check if weights need to be initialized and raise an error if the
        # initialization if being skipped
        if not init_weights and all(w is None for w in self.nn.weights):
            raise ValueError(
                "Weights must be initialized if not previously initialized."
            )

        # Initialize network weights and retrieve the random seed
        # If init_weights is False, a copy of the current weights is passed
        # to the function. This avoids modifying the original weights but
        # still allows the function to run and return a generated seed
        seed = initialize_weights(
            architecture=self.nn.architecture,
            weights=(
                self.nn.weights
                if init_weights
                else [w.copy() for w in self.nn.weights]
            ),
            bounds=self.nn.training_params.bounds,
            seed=self.nn.training_params.seed
        )

        # Initialize TrainingLog instance
        self.training_log = TrainingLog(
            metrics=Metrics(
                training={}
            ),
            seed=seed,
            stopping_cause=[],
            eta=(
                []
                if self.nn.update_params.decay_rate is not None
                else None
            )
        )

        # Initialize progress logs buffer
        self._progress_logs = deque(maxlen=10)

    def _progress(
            self,
            live: Live
            ) -> None:
        """
        Displays the last 10 training progress updates.
        Uses hr_dict to convert metric names to human-readable ones
        to be printed in the console.
        """
        metrics = self.training_log.metrics

        # Iterate trought the dictioniary keys and take the first value
        # a.k.a. a list of the first available computed metric to infer epoch number
        epoch = len(
            next(iter(metrics.training.values()))
        )
        message = f"Epoch {epoch}:\n"

        for name, values in metrics.training.items():
            message += f"{hr_dict[name]}: {values[-1]:.5g}, "
        if metrics.validation is not None:
            message += "\n"
            for name, values in metrics.validation.items():
                message += f"validation {hr_dict[name]}: {values[-1]:.5g}, "

        self._progress_logs.append(Text(message))
        live.update(Group(*self._progress_logs), refresh=True)

    def training_loop(
            self,
            input_vector: np.ndarray,
            target_vector: np.ndarray,
            valid_input_vector: np.ndarray | None = None,
            valid_target_vector: np.ndarray | None = None
            ) -> TrainingLog:
        """
        Executes the neural network training loop.

        Parameters
        ----------
        input_vector : np.ndarray
            Vector containing the input features for the training examples.
        target_vector : np.ndarray
            Vector containing the target values for the training examples.
        valid_input_vector : np.ndarray or None, default=None
            Vector containing the input features for the validation examples.
        valid_target_vector : np.ndarray or None, default=None
            Vector containing the target values for the validation examples.

        Returns
        -------
        TrainingLog
            Training log containing the recorded training losses,
            validation losses (if enabled), stopping causes, random
            seed, and training timestamps.

        Notes
        -----
        The training loop terminates when at least one configured
        stopping criterion is met.
        """
        # Initialize previous weights deltas to zero
        previous_weights_deltas = [
            np.zeros_like(w) for w in self.nn.weights
        ]

        # Initialize the training and validation metrics in the training log
        self.training_log.metrics.validation = (
            {}
            if (
                valid_input_vector is not None
                and valid_target_vector is not None
            )
            else None
        )

        # Initialize an instance of StoppingManager
        st = StoppingManager(
            nn=self.nn,
            training_log=self.training_log
        )

        # Store training starting time in training_log
        self.training_log.training_start_stop = [datetime.now()]

        with (
            Live(
                Group(),
                refresh_per_second=10,
                transient=False
            ) if self.verbose else nullcontext(None)
        ) as live:
            # Loop until a stopping condition is met
            while True:
                # Propagate through the network
                weights_gradients, computed_metrics = propagate(
                    nn=self.nn,
                    input_vector=input_vector,
                    target_vector=target_vector,
                    metrics=self.metrics
                )
                self.training_log.metrics.record(
                    computed_metrics=computed_metrics
                )

                # If needed propagate the validation set trough the network
                if (
                    valid_input_vector is not None
                    and valid_target_vector is not None
                ):
                    val_computed_metrics = propagate_valid(
                        nn=self.nn,
                        input_vector=valid_input_vector,
                        target_vector=valid_target_vector,
                        metrics=self.metrics
                    )
                    self.training_log.metrics.record(
                        computed_metrics=val_computed_metrics,
                        validation=True
                    )

                if self.verbose:
                    self._progress(live)

                # Evaluate stopping criteria
                st.check_stopping(
                    weights_gradients=weights_gradients
                )
                # Stop training if a stopping condition is met
                if self.training_log.stopping_cause:
                    break

                # Update learning rate if needed
                if self.nn.update_params.decay_rate is not None:
                    epoch = len(next(iter(self.training_log.metrics.training.values()))) - 1

                    self.nn.update_params.eta = (
                        self.initial_eta *
                        self.nn.update_params.decay_rate ** epoch
                    )
                    self.training_log.eta.append(self.nn.update_params.eta)

                # Full-batch training
                if self.nn.training_params.batch_size is None:
                    previous_weights_deltas = update_weights(
                        weights=self.nn.weights,
                        weights_gradients=weights_gradients,
                        previous_weights_deltas=previous_weights_deltas,
                        update_params=self.nn.update_params
                    )
                # Mini-batch training
                else:
                    previous_weights_deltas = update_mini_batches(
                        nn=self.nn,
                        previous_weights_deltas=previous_weights_deltas,
                        input_vector=input_vector,
                        target_vector=target_vector,
                        seed=self.nn.training_params.seed
                    )

        # Store training stopping time in training_log
        self.training_log.training_start_stop.append(datetime.now())

        if self.verbose:
            self.log()

        return self.training_log

    def log(
            self
            ) -> None:
        """
        Prints the training log to the console, if available.
        """
        if self.training_log is not None:
            print(self.training_log)
