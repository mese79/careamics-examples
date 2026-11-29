import marimo

__generated_with = "0.25.2"
app = marimo.App(width="medium")


@app.cell(hide_code=True)
def _():
    import marimo as mo

    return (mo,)


@app.cell
def _():
    from pathlib import Path

    import matplotlib.pyplot as plt
    import numpy as np
    import tifffile
    from careamics import CAREamist
    from careamics.config import create_n2v_config
    from careamics.utils.get_device import get_device
    from careamics.plotting import plot_loss
    from careamics_portfolio import PortfolioManager

    return (
        CAREamist,
        Path,
        PortfolioManager,
        create_n2v_config,
        get_device,
        plot_loss,
        plt,
        tifffile,
    )


@app.cell
def _(get_device):
    device = get_device()
    if device in ["cuda", "mps"]:
        print("Using GPU acceleration!")
    else:
        print("Running on CPU.")
    return


@app.cell
def _(Path, PortfolioManager):
    # instantiate data portfolio manager
    portfolio = PortfolioManager()

    # and download the data
    root_path = Path("./data")
    files = portfolio.denoising.N2V_SEM.download(root_path)
    return files, portfolio


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Getting the short data description by calling `portfolio.denoising.N2V_SEM.description` :
    """)
    return


@app.cell(hide_code=True)
def _(mo, portfolio):
    _description = mo.md(f"#### Data Description:\n{portfolio.denoising.N2V_SEM.description}")
    mo.callout(
        value=_description,
        kind="info",
    )
    return


@app.cell
def _(files, plt, tifffile):
    # load training and validation image and show them side by side
    train_image = tifffile.imread(files[0])
    val_image = tifffile.imread(files[1])

    fig, ax = plt.subplots(1, 2, figsize=(10, 5))
    ax[0].imshow(train_image, cmap="gray")
    ax[0].set_title("Training Image")
    ax[1].imshow(val_image, cmap="gray")
    ax[1].set_title("Validation Image")

    plt.show()
    return train_image, val_image


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Train with `CAREamics`

    The easiest way to use CAREamics is to create a configuration and a `CAREamist`.

    ### Create the configuration

    The configuration can be built from scratch, giving the user full control over the various
    parameters available in CAREamics. However, a straightforward way to create a configuration
    for a particular algorithm is to use one of the convenience functions.

    There the switch between Noise2Void and N2V2 is done by changing the `use_n2v2` parameter.
    """)
    return


@app.cell
def _(create_n2v_config):
    use_n2v2 = False
    algo = "n2v2" if use_n2v2 else "n2v"

    config = create_n2v_config(
        experiment_name=f"sem_{algo}",
        data_type="array",
        axes="YX",
        patch_size=(64, 64),
        batch_size=16,
        num_epochs=2,
        use_n2v2=use_n2v2,
    )
    return (config,)


@app.cell(hide_code=True)
def _(config, mo):
    mo.md(f"```json\n{config.model_dump_json(indent=2)}\n```")
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Train

    A `CAREamist` can be created using a configuration alone, and then be trained by using
    the data already loaded in memory.
    """)
    return


@app.cell
def _(CAREamist, config, train_image, val_image):
    # instantiate a CAREamist
    careamist = CAREamist(config=config)

    # train
    # with mo.capture_stdout() as output:
    careamist.train(
        train_data=train_image,
        val_data=val_image,
    )
    return (careamist,)


@app.cell
def _():
    # print(output.getvalue())
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Plot Training Losses
    """)
    return


@app.cell
def _(careamist, plot_loss):
    report = careamist.get_losses()
    plot_loss(report)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Predict with `CAREamics`

    Prediction is done with the same `CAREamist` used for training. Because the image is large
    we predict using tiling.
    """)
    return


@app.cell
def _(careamist, train_image):
    predictions, sources = careamist.predict(
        pred_data=train_image,
        tile_size=(256, 256),
    )
    return (predictions,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Visualize the prediction
    """)
    return


@app.cell
def _(plt, predictions, train_image):
    # Show the full image and crops
    x_start, x_end = 600, 850
    y_start, y_end = 200, 450

    fig2, axes = plt.subplots(2, 2, figsize=(10, 10))

    axes[0, 0].imshow(train_image, cmap="gray")
    axes[0, 1].imshow(predictions[0], cmap="gray")
    axes[1, 0].imshow(train_image[y_start:y_end, x_start:x_end], cmap="gray")
    axes[1, 1].imshow(predictions[0][y_start:y_end, x_start:x_end], cmap="gray")

    plt.show()
    return


@app.cell
def _():
    return


if __name__ == "__main__":
    app.run()
