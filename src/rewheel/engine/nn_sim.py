"""nn_simulator main module. Contains the NeuralNetwork class."""
import numpy as np
from .classes import (
    TrainingParameters,
    UpdateParameters,
    Architecture,
    TrainingLog,
    StoppingCriteria
)
from .propagation import forward_propagation
from .utils import (
    check_input,
    initialize_weights,
    check_matching_samples,
    check_loss
)
from .training.trainer import Trainer
from .evaluation.utils import check_metrics
from .evaluation import compute_metrics

class NeuralNetwork:
    """
    Implement a feedforward neural network.

    This class provides the main interface for creating, training and
    using a neural network. It manages the network architecture, weight
    matrices, training and update parameters, and training history.

    The network supports saving and loading models, making predictions
    and training using the configured optimization parameters.

    Parameters
    ----------
    architecture : Architecture
        Architecture defining the number of neurons and activation
        functions in each layer.
    training_parameters : TrainingParameters, default=None
        Parameters controlling the training process and its stopping
        criteria. If None, training parameters must be provided when
        calling the train method.
    update_parameters : UpdateParameters, default=None
        Parameters controlling weight updates, including learning rate,
        momentum and regularization. If None, update parameters must be
        provided when calling the train method.
    stopping_criteria : StoppingCriteria or None, default=None
        Criteria determining when the training process terminates.
        If None, they must be provided before calling the train method.
    loss : str, default='HMSE'
        Loss function used to evaluate the network predictions
        during training.

    Attributes
    ----------
    architecture : Architecture
        Architecture of the neural network.
    weights : list of numpy.ndarray or None
        List of weight matrices connecting consecutive layers.
        Initialized during the first training process or when loading
        a model.
    update_params : UpdateParameters or None
        Parameters controlling weight updates.
    training_params : TrainingParameters or None
        Parameters controlling the training process.
    stopping_crit : StoppingCriteria or None
        Criteria determining when the training process terminates.
    loss : str
        Loss function used to evaluate the network predictions
        during training.
    training_log : TrainingLog or None
        Log containing the results and history of the latest training
        process.

    Notes
    -----
    The input and target datasets are expected to have examples
    arranged in columns.
    """

    def __init__(
            self,
            architecture: Architecture,
            training_parameters: TrainingParameters | None = None,
            update_parameters: UpdateParameters | None = None,
            stopping_criteria: StoppingCriteria | None = None,
            loss: str = 'HMSE'
            ):
        # Initialize nn architecture attribute
        self.architecture = architecture
        # Initialize layer weights matrices list
        self.weights: list[np.ndarray | None] = [
            None
        ] * len(self.architecture.layers)
        # Initialize nn training/update parameters attributes
        self.update_params = update_parameters
        self.training_params = training_parameters
        self.stopping_crit = stopping_criteria
        # Initialize loss attribute
        check_loss(
            act_funcs=self.architecture.act_funcs,
            loss=loss
        )
        self.loss = loss.upper()
        # Initialize training log attribute to None
        self.training_log: TrainingLog = None

    def __repr__(self) -> str:
        weights_initialized = all(
            w is not None for w in self.weights
        )
        weights_status = (
            "initialized"
            if weights_initialized
            else "uninitialized"
        )

        nn_weights = [None] * len(self.architecture.layers)
        initialize_weights(self.architecture, nn_weights)
        total_params = sum(w.size for w in nn_weights)
        lines = [
            "NeuralNetwork(",
            f"    Architecture = {self.architecture},",
            f"    Weights status = {weights_status},",
            f"    Total trainable parameters = {total_params},"
        ]
        if self.training_params is not None:
            lines.append(
                f"    training_params = {self.training_params},"
            )
        if self.update_params is not None:
            lines.append(
                f"    update_params = {self.update_params},"
            )
        if self.stopping_crit is not None:
            lines.append(
                f"    stopping_crit = {self.stopping_crit},"
            )
        if self.training_log is not None:
            lines.append(
                f"    training_log = {self.training_log},"
            )
        lines.append(")")

        return "\n".join(lines)

    def configure(
            self,
            update_params: UpdateParameters | None = None,
            training_params: TrainingParameters | None = None,
            stopping_crit: StoppingCriteria | None = None,
            loss: str | None = None
            ) -> None:
        """
        Configure the training and update parameters of the network.

        Only the parameters explicitly provided are updated. Parameters
        passed as None leave the corresponding attributes unchanged.

        Parameters
        ----------
        update_params : UpdateParameters or None, default=None
            Parameters controlling weight updates, including learning
            rate, momentum and regularization.
        training_params : TrainingParameters or None, default=None
            Parameters controlling the training process, including
            batch size and weight initialization settings.
        stopping_crit : StoppingCriteria or None, default=None
            Criteria determining when the training process terminates.
        loss : str or None, default=None
            Loss function used to evaluate network predictions during
            training. Must be compatible with the output layer
            activation function.

        Raises
        ------
        ValueError
            If the specified loss function is unsupported or incompatible
            with the output layer activation function.
        """
        if update_params is not None:
            self.update_params = update_params
        if training_params is not None:
            self.training_params = training_params
        if stopping_crit is not None:
            self.stopping_crit = stopping_crit
        if loss is not None:
            check_loss(
                act_funcs=self.architecture.act_funcs,
                loss=loss
            )
            self.loss = loss.upper()

    @check_input
    def predict(
            self,
            input_vector: np.ndarray
            ) -> np.ndarray:
        """
        Compute the neural network predictions.

        Performs forward propagation on the provided input examples
        and returns the output of the final network layer.

        Parameters
        ----------
        input_vector : np.ndarray
            Input vector to be forwarded into the neural network.

        Returns
        -------
        numpy.ndarray
            Predictions produced by the output layer. Each column
            corresponds to an input example.
        """
        # Checks if the model has been trained or loaded from
        # memory before attempting a prediction
        if all(w is None for w in self.weights):
            raise RuntimeError(
                "Cannot perform prediction: the model has not been trained or " \
                "loaded from memory."
            )

        # Performs forward propagation in the neural network
        results = forward_propagation(
            weights=self.weights,
            act_funcs=self.architecture.act_funcs,
            input_vector=input_vector
        )
        output_vector = results.output_vectors[-1]

        # Returns only the output layer output vector
        # a.k.a. final prediction
        return output_vector

    @check_input
    def train(
            self,
            input_vector: np.ndarray,
            target_vector: np.ndarray,
            metrics: tuple[str, ...] = (),
            valid_input_vector: np.ndarray | None = None,
            valid_target_vector: np.ndarray | None = None,
            init_weights: bool = True,
            verbose: bool = True
            ) -> None:
        """
        Train the neural network using the provided dataset.

        Initializes the network weights if necessary and performs
        training according to the configured training, update and
        stopping parameters.

        The training history is stored in the ``training_log``
        attribute after the training process is completed.

        Parameters
        ----------
        input_vector : np.ndarray
            Training input data, with features arranged in rows and
            examples arranged in columns.
        target_vector : np.ndarray
            Training target values, with output features arranged
            in rows and examples arranged in columns.
        valid_input_vector : np.ndarray or None, default=None
            Validation input data, with features arranged in rows
            and examples arranged in columns. Required when
            validation-loss-based early stopping is enabled.
        valid_target_vector : np.ndarray or None, default=None
            Validation target values, with output features arranged
            in rows and examples arranged in columns. Required when
            validation-loss-based early stopping is enabled.

        Raises
        ------
        ValueError
            If input_vector and target_vector do not contain the
            same number of examples.
        ValueError
            If validation input data is provided without validation
            target data, or vice versa.
        ValueError
            If validation-loss-based early stopping is enabled but
            either validation dataset is missing.

        Notes
        -----
        The network weights are initialized by the Trainer if they
        have not already been initialized.

        The training results are stored in the ``training_log``
        attribute.
        """
        # Check target_vector type
        if not isinstance(target_vector, np.ndarray):
            target_vector = np.asarray(target_vector)
        # Check if input_vector and target_vector cotain the same number of examples
        check_matching_samples(input_vector, target_vector)

        # Check if both validation vectors are passed to the function
        only_input = valid_input_vector is not None and valid_target_vector is None
        only_target = valid_input_vector is None and valid_target_vector is not None
        if only_input or only_target:
            raise ValueError(
                "Both validation input vector and target vector must be passed during training."
            )
        # Check validation vectors type
        if valid_input_vector is not None and valid_target_vector is not None:
            if not isinstance(valid_input_vector, np.ndarray):
                valid_input_vector = np.asarray(valid_input_vector)
            if not isinstance(valid_target_vector, np.ndarray):
                valid_target_vector = np.asarray(valid_target_vector)
            check_matching_samples(valid_input_vector, valid_target_vector)

        # Normalize metrics input
        if isinstance(metrics, str):
            metrics = (metrics,)
        else:
            metrics = tuple(metrics)

        # Check requested metrics
        check_metrics(
            metrics=metrics,
            network=self
        )

        # Always include the training loss
        metrics = tuple(dict.fromkeys((*metrics, self.loss)))

        # Initialize Trainer instance
        tr = Trainer(
            neural_network=self,
            metrics=metrics,
            init_weights=init_weights,
            verbose=verbose
        )

        # Start training loop
        self.training_log = tr.training_loop(
            input_vector=input_vector,
            target_vector=target_vector,
            valid_input_vector=valid_input_vector,
            valid_target_vector=valid_target_vector
        )

    @check_input
    def evaluate(
            self,
            input_vector: np.ndarray,
            target_vector: np.ndarray,
            metrics: tuple[str, ...] = (),
            threshold: float = 0.5
            ) -> dict[str, float]:
        """
        Evaluate the neural network on a given dataset.

        Computes the requested evaluation metrics using the network
        predictions and the provided target values.

        Parameters
        ----------
        input_vector : np.ndarray
            Input data, with features arranged in rows and
            examples arranged in columns.
        target_vector : np.ndarray
            Target values, with output features arranged in rows
            and examples arranged in columns.
        metrics : tuple of str, default=()
            Evaluation metrics to compute.
        threshold : float, default=0.5
            Classification threshold used by binary classification
            metrics.

        Returns
        -------
        dict[str, float]
            Dictionary containing the requested evaluation metrics.

        Raises
        ------
        ValueError
            If input_vector and target_vector do not contain the
            same number of examples, or if the requested metrics
            are unsupported or incompatible with the network.
        """
        # Check target vector type
        if not isinstance(target_vector, np.ndarray):
            target_vector = np.asarray(target_vector)

        # Check matching number of samples
        check_matching_samples(input_vector, target_vector)

        # Normalize metrics input
        if isinstance(metrics, str):
            metrics = (metrics,)
        else:
            metrics = tuple(metrics)

        # Validate requested metrics
        check_metrics(
            metrics=metrics,
            network=self
        )

        # Compute network predictions
        prediction = self.predict(
            input_vector=input_vector
        )

        # Compute requested metrics
        results = compute_metrics(
            output_vector=prediction,
            target_vector=target_vector,
            metrics=metrics,
            threshold=threshold,
            network=self
        )

        if 'ACC' in results.keys():
            print(f"Accuracy: {results['ACC']*100:.3g}%")

        return results
