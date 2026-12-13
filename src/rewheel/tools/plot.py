"Moduel containing functions to easely create different useful plots."
import math
import matplotlib.pyplot as plt
import numpy as np
from ..engine import NeuralNetwork

def plot_loss(
        network: NeuralNetwork,
        validation_loss: bool = True,
        file_path: str | None = None,
        log_scale: bool = False,
        init_run: bool = False,
        **kwargs
        ) -> None:
    """
    Plot the training and validation loss over epochs. 

    Parameters
    ----------
    network : NeuralNetwork
        Trained neural network.
    validation_loss : list of float or None, default=None
        Validation loss values.
        If None, only the training loss is plotted.
    file_path : str or None, default=None
        Path where the plot should be saved.
        If None, the plot is displayed instead.
    log_scale : bool, default=False
        If True set the plot y-axis scale to logarithmic.
    init_run : bool, default=False
        If True, include the initial loss (before the first epoch).
    **kwargs
        Additional keyword arguments for plot customization:
        - figsize : tuple of float, optional
            Figure dimensions in inches. Defaults to (10, 6).
        - show_grid : bool, optional
            Whether to display the plot grid. Defaults to True.
        - linestyle : str, optional
            Grid line style. Defaults to '--'.
    """
    # Automatically retrive loss and validation loss
    metrics = network.training_log.metrics
    loss = metrics.training[network.loss]
    valid_loss = (
        metrics.validation[network.loss]
        if metrics.validation is not None
        else None
    )

    # Remove the first element (random weights) if init_run is False
    if not init_run:
        loss = loss[1:]
        valid_loss = (
            valid_loss[1:]
            if valid_loss is not None
            else None
        )

    epochs = np.arange(1, len(loss) + 1)

    fig, ax = plt.subplots(
        figsize=kwargs.get("figsize", (10, 6))
    )
    ax.plot(epochs, loss, label="Training loss")

    if valid_loss is not None and validation_loss:
        valid_epochs = np.linspace(
            1, len(loss), len(valid_loss)
        )
        ax.plot(valid_epochs, valid_loss, label="Validation loss")
        ax.set_title("Training and Validation Loss")
    else:
        ax.set_title("Training Loss")

    ax.set_xlabel("Epoch")
    ax.set_ylabel("Loss")
    if log_scale:
        ax.set_yscale("log")
    ax.grid(
        visible=kwargs.get("show_grid", True),
        linestyle=kwargs.get("linestyle", "--"),
        alpha=0.5
    )
    ax.legend()
    fig.tight_layout()

    if file_path is not None:
        fig.savefig(file_path, dpi=300, bbox_inches="tight")
        plt.close(fig)
    else:
        plt.show()

def plot_accuracy(
        network: NeuralNetwork,
        validation_acc: bool = True,
        file_path: str | None = None,
        log_scale: bool = False,
        init_run: bool = False,
        **kwargs
        ) -> None:
    """
    Plot the training and validation accuracy over epochs.

    Parameters
    ----------
    network : NeuralNetwork
        Trained neural network.
    validation_acc : bool, default=True
        Validation accuracy values.
        If None, only the training accuracy is plotted.
    file_path : str or None, default=None
        Path where the plot should be saved.
        If None, the plot is displayed instead.
    log_scale : bool, default=False
        If True set the plot y-axis scale to logarithmic.
    init_run : bool, default=False
        If True, include the initial accuracy (before the first epoch).
    **kwargs
        Additional keyword arguments for plot customization:
        - figsize : tuple of float, optional
            Figure dimensions in inches. Defaults to (10, 6).
        - show_grid : bool, optional
            Whether to display the plot grid. Defaults to True.
        - linestyle : str, optional
            Grid line style. Defaults to '--'.
    """
    # Automatically retrive accuracy and validation accuracy
    metrics = network.training_log.metrics
    acc = metrics.training['ACC']
    valid_acc = (
        metrics.validation['ACC']
        if metrics.validation is not None
        else None
    )

    # Remove the first element (random weights) if init_run is False
    if not init_run:
        acc = acc[1:]
        valid_acc = (
            valid_acc[1:]
            if valid_acc is not None
            else None
        )

    epochs = np.arange(1, len(acc) + 1)

    fig, ax = plt.subplots(
        figsize=kwargs.get("figsize", (10, 6))
    )

    ax.plot(epochs, acc, label="Training accuracy")
    if valid_acc is not None and validation_acc:
        valid_epochs = np.linspace(
            1, len(acc), len(valid_acc)
        )
        ax.plot(valid_epochs, valid_acc, label="Validation accuracy")
        ax.set_title("Training and Validation accuracy")
    else:
        ax.set_title("Training accuracy")

    ax.set_xlabel("Epoch")
    ax.set_ylabel("Accuracy")
    if log_scale:
        ax.set_yscale("log")
    ax.grid(
        visible=kwargs.get("show_grid", True),
        linestyle=kwargs.get("linestyle", "--"),
        alpha=0.5
    )
    ax.legend()
    fig.tight_layout()

    if file_path is not None:
        fig.savefig(file_path, dpi=300, bbox_inches="tight")
        plt.close(fig)
    else:
        plt.show()

def plot_confusion(
        matrix: np.ndarray,
        file_path: str | None = None,
        **kwargs
        ) -> None:
    """
    Plot a confusion matrix or a collection of multilabel confusion matrices.

    Parameters
    ----------
    matrix : numpy.ndarray
        Confusion matrix. Can be either:
        - A 2D square array representing a standard confusion matrix.
        - A 3D array containing one 2x2 confusion matrix per class.
    file_path : str or None, default=None
        Path where the plot should be saved.
        If None, the plot is displayed instead.
    **kwargs
        Additional keyword arguments for plot customization:
        - figsize : tuple of float, optional
            Figure dimensions in inches.
        - cmap : str, optional
            Colormap used for the heatmaps. Defaults to 'Blues'.
        - annot : bool, optional
            Whether to display values inside the cells. Defaults to True.
        - fmt : str, optional
            Number format for cell annotations. Defaults to 'd'.
    """
    if matrix.ndim == 2:
        fig, ax = plt.subplots(figsize=kwargs.get("figsize", (8, 6)))

        im = ax.imshow(matrix, cmap=kwargs.get("cmap", "Blues"))
        ax.set_title("Confusion Matrix")
        ax.set_xlabel("Predicted label")
        ax.set_ylabel("True label")
        ax.set_xticks(np.arange(matrix.shape[1]))
        ax.set_yticks(np.arange(matrix.shape[0]))

        if kwargs.get("annot", True):
            threshold = matrix.max() / 2
            for i in range(matrix.shape[0]):
                for j in range(matrix.shape[1]):
                    ax.text(
                        j, i,
                        format(matrix[i, j], kwargs.get("fmt", "d")),
                        ha="center",
                        va="center",
                        color="white" if matrix[i, j] > threshold else "black"
                    )

        fig.colorbar(im, ax=ax)

    else:
        n_classes = matrix.shape[0]
        n_cols = math.ceil(math.sqrt(n_classes))
        n_rows = math.ceil(n_classes / n_cols)

        fig, axes = plt.subplots(
            n_rows,
            n_cols,
            figsize=kwargs.get("figsize", (5 * n_cols, 4 * n_rows)),
            squeeze=False
        )

        for i, ax in enumerate(axes.flat):
            if i >= n_classes:
                ax.set_visible(False)
                continue

            data = matrix[i]
            im = ax.imshow(data, cmap=kwargs.get("cmap", "Blues"))
            ax.set_title(f"Class {i}")
            ax.set_xlabel("Predicted label")
            ax.set_ylabel("True label")
            ax.set_xticks(np.arange(data.shape[1]))
            ax.set_yticks(np.arange(data.shape[0]))

            if kwargs.get("annot", True):
                threshold = data.max() / 2
                for j in range(data.shape[0]):
                    for k in range(data.shape[1]):
                        ax.text(
                            k, j,
                            format(data[j, k], kwargs.get("fmt", "d")),
                            ha="center",
                            va="center",
                            color="white" if data[j, k] > threshold else "black"
                        )

        fig.colorbar(im, ax=axes.ravel().tolist())

    fig.tight_layout()

    if file_path is not None:
        fig.savefig(file_path, dpi=300, bbox_inches="tight")
        plt.close(fig)
    else:
        plt.show()

def compact_plot(
        network: NeuralNetwork,
        matrix: np.ndarray,
        title: str | None = None,
        validation: bool = True,
        file_path: str | None = None,
        log_scale: bool = False,
        init_run: bool = False,
        **kwargs
        ) -> None:
    """
    Plot training loss, accuracy and confusion matrix in a single figure.

    Parameters
    ----------
    network : NeuralNetwork
        Trained neural network.
    matrix : numpy.ndarray
        Confusion matrix. Can be either:
        - A 2D square array representing a standard confusion matrix.
        - A 3D array containing one 2x2 confusion matrix per class.
    title : str or None, default=None
        General title of the figure.
    validation : bool, default=True
        If True, plot validation metrics when available.
    file_path : str or None, default=None
        Path where the plot should be saved.
        If None, the plot is displayed instead.
    log_scale : bool, default=False
        If True, set the loss and accuracy y-axes to logarithmic scale.
    init_run : bool, default=False
        If True, include the initial metrics (before the first epoch).
    **kwargs
        Additional keyword arguments for plot customization:
        - figsize : tuple of float, optional
            Figure dimensions in inches. Defaults to (16, 5).
        - show_grid : bool, optional
            Whether to display the plot grid. Defaults to True.
        - linestyle : str, optional
            Grid line style. Defaults to '--'.
        - cmap : str, optional
            Colormap used for the confusion matrix. Defaults to 'Blues'.
        - annot : bool, optional
            Whether to display values inside the confusion matrix.
            Defaults to True.
        - fmt : str, optional
            Number format for confusion matrix annotations.
            Defaults to 'd'.
    """
    figsize = kwargs.get("figsize", (16, 5))
    show_grid = kwargs.get("show_grid", True)
    linestyle = kwargs.get("linestyle", "--")

    cmap = kwargs.get("cmap", "Blues")
    annot = kwargs.get("annot", True)
    fmt = kwargs.get("fmt", "d")

    metrics = network.training_log.metrics

    loss = metrics.training[network.loss]
    acc = metrics.training["ACC"]

    valid_loss = (
        metrics.validation[network.loss]
        if metrics.validation is not None and validation
        else None
    )

    valid_acc = (
        metrics.validation["ACC"]
        if metrics.validation is not None and validation
        else None
    )

    if not init_run:
        loss = loss[1:]
        acc = acc[1:]

        valid_loss = (
            valid_loss[1:]
            if valid_loss is not None
            else None
        )

        valid_acc = (
            valid_acc[1:]
            if valid_acc is not None
            else None
        )

    epochs = np.arange(1, len(loss) + 1)

    fig = plt.figure(figsize=figsize)

    gs = fig.add_gridspec(1, 3)

    ax_loss = fig.add_subplot(gs[0, 0])
    ax_acc = fig.add_subplot(gs[0, 1])

    # Loss plot
    ax_loss.plot(epochs, loss, label="Training loss")

    if valid_loss is not None:
        valid_epochs = np.linspace(
            1, len(loss), len(valid_loss)
        )
        ax_loss.plot(
            valid_epochs,
            valid_loss,
            label="Validation loss"
        )
        ax_loss.set_title("Training and Validation Loss")
    else:
        ax_loss.set_title("Training Loss")

    ax_loss.set_xlabel("Epoch")
    ax_loss.set_ylabel("Loss")

    if log_scale:
        ax_loss.set_yscale("log")

    ax_loss.grid(
        visible=show_grid,
        linestyle=linestyle,
        alpha=0.5
    )
    ax_loss.legend()

    # Accuracy plot
    ax_acc.plot(epochs, acc, label="Training accuracy")

    if valid_acc is not None:
        valid_epochs = np.linspace(
            1, len(acc), len(valid_acc)
        )
        ax_acc.plot(
            valid_epochs,
            valid_acc,
            label="Validation accuracy"
        )
        ax_acc.set_title("Training and Validation Accuracy")
    else:
        ax_acc.set_title("Training Accuracy")

    ax_acc.set_xlabel("Epoch")
    ax_acc.set_ylabel("Accuracy")

    if log_scale:
        ax_acc.set_yscale("log")

    ax_acc.grid(
        visible=show_grid,
        linestyle=linestyle,
        alpha=0.5
    )
    ax_acc.legend()

    # Confusion matrix plot
    def draw_heatmap(ax, data, heatmap_title=None):
        im = ax.imshow(data, cmap=cmap)

        if heatmap_title is not None:
            ax.set_title(heatmap_title)

        ax.set_xlabel("Predicted label")
        ax.set_ylabel("True label")

        ax.set_xticks(np.arange(data.shape[1]))
        ax.set_yticks(np.arange(data.shape[0]))

        if annot:
            threshold = data.max() / 2

            for i in range(data.shape[0]):
                for j in range(data.shape[1]):
                    ax.text(
                        j, i, format(data[i, j], fmt),
                        ha="center",
                        va="center",
                        color=(
                            "white"
                            if data[i, j] > threshold
                            else "black"
                        )
                    )

        return im

    if matrix.ndim == 2:
        ax_cm = fig.add_subplot(gs[0, 2])

        im = draw_heatmap(
            ax_cm,
            matrix,
            "Confusion Matrix"
        )

        fig.colorbar(im, ax=ax_cm)

    else:
        n_classes = matrix.shape[0]
        n_cols = math.ceil(math.sqrt(n_classes))
        n_rows = math.ceil(n_classes / n_cols)

        cm_gs = gs[0, 2].subgridspec(
            n_rows,
            n_cols
        )

        axes = []

        for i in range(n_classes):
            ax = fig.add_subplot(
                cm_gs[i // n_cols, i % n_cols]
            )

            im = draw_heatmap(
                ax,
                matrix[i],
                f"Class {i}"
            )

            axes.append(ax)

        fig.colorbar(im, ax=axes)

    if title is not None:
        fig.suptitle(title, fontsize=16)

    fig.tight_layout()

    if title is not None:
        fig.subplots_adjust(top=0.88)

    if file_path is not None:
        fig.savefig(
            file_path,
            dpi=300,
            bbox_inches="tight"
        )
        plt.close(fig)
    else:
        plt.show()
