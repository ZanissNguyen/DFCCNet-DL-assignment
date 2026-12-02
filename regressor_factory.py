
from model import DensityRegressor, DensityRegressorEnhance


def build_regressor(cfg):
    model_cfg = cfg.model

    architecture = model_cfg["architecture"]
    input_channels = model_cfg["input_channels"]
    pool = model_cfg["pool"]

    if architecture == "baseline":
        return DensityRegressor(
            input_channels,
            pool=pool
        )

    elif architecture == "enhanced":
        enhancement = model_cfg["enhancement"]

        return DensityRegressorEnhance(
            input_channels,
            pool=pool,
            use_residual=enhancement["use_residual"],
            use_multiscale=enhancement["use_multiscale"],
            use_skip=enhancement["use_skip"]
        )

    raise ValueError(
        f"Unsupported architecture: {architecture}"
    )
