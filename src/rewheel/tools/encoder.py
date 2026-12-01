import numpy as np
from ..engine import NeuralNetwork, Architecture

def encode(
    network: NeuralNetwork,
    splitting_layer: int | None = None
    ) -> tuple[NeuralNetwork, NeuralNetwork]:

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

    encoder = NeuralNetwork(
        architecture=Architecture(
            input_vector_size=parent.input_vector_size,
            layers=reverse_architecture[:splitting_layer+1]
        ),
        loss=network.loss
    )
    encoder.weights = network.weights[:splitting_layer+1]

    decoder = NeuralNetwork(
        architecture=Architecture(
            input_vector_size=encoder.architecture.layers[-1],
            layers=reverse_architecture[splitting_layer+1:]
        ),
        loss=network.loss
    )
    decoder.weights = network.weights[splitting_layer+1:]

    return encoder, decoder
