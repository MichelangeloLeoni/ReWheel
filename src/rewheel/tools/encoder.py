"""Module containing function to split an autoencoder into an encoder and a decoder."""
import numpy as np
from ..engine import NeuralNetwork, Architecture

def encode(
        network: NeuralNetwork,
        splitting_layer: int | None = None,
        encoder_loss: str | None = None,
        decoder_loss: str | None = None
        ) -> tuple[NeuralNetwork, NeuralNetwork]:
    """
    Splits a trained autoencoder into an encoder and a decoder.

    Parameters
    ----------
    network : NeuralNetwork
        A trained autoencoder neural network.
    splitting_layer : int, optional
        The index of the layer where the autoencoder should be split.
        If None, the layer with the smallest number of units is used.
    encoder_loss : str, optional
        The loss function to be used for the encoder. If None, the loss
        function of the original autoencoder is used.
    decoder_loss : str, optional
        The loss function to be used for the decoder. If None, the loss
        function of the original autoencoder is used.

    Returns
    -------
    tuple[NeuralNetwork, NeuralNetwork]
        A tuple containing the encoder and decoder neural networks.
    
    Raises
    ------
    ValueError
        If the input and output layers of the autoencoder do not have the same
        number of units
    ValueError
        If the weights of the autoencoder are not initialized.
    """
    if network.architecture.input_vector_size != network.architecture.layers[-1]:
        raise ValueError(
            "To construct an autoencoder input and output layers number of units must match."
        )

    weights_initialized = all(
        w is not None for w in network.weights
    )
    if not weights_initialized:
        raise ValueError(
            "An encoder and decoder can be obtained only from a trained network."
        )

    if splitting_layer is None:
        splitting_layer = np.argmin(network.architecture.layers)

    parent = network.architecture
    reverse_architecture = list(zip(parent.layers, parent.act_funcs))

    if encoder_loss is not None:
        loss = encoder_loss
    else:
        loss = network.loss

    encoder = NeuralNetwork(
        architecture=Architecture(
            input_vector_size=parent.input_vector_size,
            layers=reverse_architecture[:splitting_layer+1]
        ),
        loss=loss
    )
    encoder.weights = network.weights[:splitting_layer+1]

    if decoder_loss is not None:
        loss = decoder_loss
    else:
        loss = network.loss

    decoder = NeuralNetwork(
        architecture=Architecture(
            input_vector_size=encoder.architecture.layers[-1],
            layers=reverse_architecture[splitting_layer+1:]
        ),
        loss=loss
    )
    decoder.weights = network.weights[splitting_layer+1:]

    return encoder, decoder
