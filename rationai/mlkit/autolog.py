import logging
import os
import tempfile
from collections.abc import Callable
from functools import partial, wraps
from pathlib import Path
from typing import Any, overload

import hydra
from hydra.core.hydra_config import HydraConfig
from omegaconf import DictConfig, OmegaConf

from rationai.mlkit.lightning.loggers import MLFlowLogger
from rationai.mlkit.stream import StreamCapture


log = logging.getLogger(__name__)


WrapperT = Callable[[DictConfig], Any]
FunctionT = Callable[[DictConfig, MLFlowLogger], Any]


@overload
def autolog(
    func: FunctionT,
    *,
    log_config: bool = True,
    log_stream: bool = True,
    log_hyperparams: bool = True,
    provenance: bool | dict[str, Any] = False,
) -> WrapperT: ...


@overload
def autolog(
    func: None = None,
    *,
    log_config: bool = True,
    log_stream: bool = True,
    log_hyperparams: bool = True,
    provenance: bool | dict[str, Any] = False,
) -> Callable[[FunctionT], WrapperT]: ...


def autolog(
    func: FunctionT | None = None,
    *,
    log_config: bool = True,
    log_stream: bool = True,
    log_hyperparams: bool = True,
    provenance: bool | dict[str, Any] = False,
) -> WrapperT | Callable[[FunctionT], WrapperT]:
    """Decorator for automatic logging.

    Args:
        func: The function to decorate
        log_config: Whether to log the hydra configuration files
        log_stream: Whether to log the std streams
        log_hyperparams: Whether to log the hyperparameters defined in the
            config.metadata.hyperparams.
        provenance: Whether to log run provenance (via ``log_provenance``)
            after the function returns. ``False`` (default) keeps the old
            behaviour. Pass ``True`` for default derivation, or a dict of
            ``log_provenance`` options, e.g.
            ``@autolog(provenance={"name": "tiles"})``. The function's return
            value is used as the output when it is a DataFrame (or a dict of
            DataFrames); anything else is treated as no output frame.
            Best-effort: a failure is logged as a warning and never breaks
            the run.
    """
    if func is None:
        return partial(
            autolog,
            log_config=log_config,
            log_stream=log_stream,
            log_hyperparams=log_hyperparams,
            provenance=provenance,
        )

    @wraps(func)
    def wrapper(config: DictConfig) -> Any:
        logger: MLFlowLogger = hydra.utils.instantiate(config.logger)

        if log_config:
            _log_config(config, logger)

        if (
            log_hyperparams
            and hasattr(config, "metadata")
            and hasattr(config.metadata, "hyperparams")
        ):
            logger.log_hyperparams(config.metadata.hyperparams)

        if log_stream:
            with StreamCapture(logger):
                result = func(config, logger)
        else:
            result = func(config, logger)

        if provenance:
            _log_run_provenance(func, logger, config, result, provenance)

        return result

    return wrapper


def _log_run_provenance(
    func: FunctionT,
    logger: MLFlowLogger,
    config: DictConfig,
    result: Any,
    provenance: bool | dict[str, Any],
) -> None:
    """Best-effort ``log_provenance`` after a stage returns."""
    from rationai.mlkit.provenance.log_provenance import (
        _coerce_output,
        log_provenance,
    )

    try:
        log_provenance(
            output=_coerce_output(result),
            logger=logger,
            config=config,
            **(provenance if isinstance(provenance, dict) else {}),
        )
    except Exception as e:
        log.warning("[autolog] %s: provenance logging failed: %s", func.__name__, e)


def _log_config(config: DictConfig, logger: MLFlowLogger) -> None:
    """Logs the hydra config."""
    with tempfile.TemporaryDirectory(dir=os.getcwd()) as tmp_dir_str:
        tmp_dir = Path(tmp_dir_str)
        with open(tmp_dir / "hydra.yaml", "w", encoding="utf-8") as file:
            OmegaConf.save(HydraConfig.get(), file)

        with open(tmp_dir / "config.yaml", "w", encoding="utf-8") as file:
            OmegaConf.save(config, file)

        with open(tmp_dir / "config-resolved.yaml", "w", encoding="utf-8") as file:
            OmegaConf.save(config, file, resolve=True)

        logger.log_artifacts(tmp_dir_str, "configs")
