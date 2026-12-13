from collections.abc import Callable
from pathlib import Path
from typing import Any, ParamSpec, cast

import lightning as pl
from lightning import Callback
from lightning.fabric.utilities.types import _PATH
from lightning.pytorch.loggers.mlflow import MLFlowLogger
from lightning.pytorch.utilities.types import _EVALUATE_OUTPUT, _PREDICT_OUTPUT
from mlflow.artifacts import download_artifacts
from omegaconf import DictConfig


ARTIFACTS_PREFIX = "mlflow-artifacts:/"
ARTIFACTS_DOWNLOAD_PATH = "mlflow_artifacts/checkpoints"


P = ParamSpec("P")


def _copy_kwargs[**P](
    _: Callable[P, None],
) -> Callable[[Callable[..., None]], Callable[P, None]]:
    def return_func(func: Callable[..., None]) -> Callable[P, None]:
        return cast("Callable[P, None]", func)

    return return_func


def _with_default_provenance(user_cbs: list[Callback]) -> list[Callback]:
    """Ensure the default provenance callbacks are present, in the right order.

    ``EnvironmentCallback`` and ``DatasetVerificationCallback`` must run their
    ``on_fit_start`` before ``ProvenanceCallback`` (which reads their results).
    Lightning 2.x runs callbacks in list order, so any missing env/verification
    callback is prepended and a missing provenance callback is appended.
    Callbacks the user already supplied are never duplicated.
    """
    from rationai.mlkit.lightning.callbacks import (
        DatasetVerificationCallback,
        EnvironmentCallback,
        ProvenanceCallback,
    )

    def has(cls: type) -> bool:
        return any(isinstance(cb, cls) for cb in user_cbs)

    front: list[Callback] = []
    if not has(EnvironmentCallback):
        front.append(EnvironmentCallback())
    if not has(DatasetVerificationCallback):
        front.append(DatasetVerificationCallback())

    back: list[Callback] = []
    if not has(ProvenanceCallback):
        back.append(ProvenanceCallback())

    return [*front, *user_cbs, *back]


class Trainer(pl.Trainer):
    @_copy_kwargs(pl.Trainer.__init__)
    def __init__(
        self,
        *,
        callbacks: dict[str, Callback]
        | DictConfig
        | list[Callback]
        | Callback
        | None = None,
        **kwargs: Any,
    ) -> None:
        # Normalize to a list so the default provenance callbacks can be
        # injected in the correct order (see _with_default_provenance).
        if callbacks is None:
            user_cbs: list[Callback] = []
        elif isinstance(callbacks, dict | DictConfig):
            user_cbs = list(callbacks.values())
        elif isinstance(callbacks, Callback):
            user_cbs = [callbacks]
        else:
            user_cbs = list(callbacks)

        # Source of the resume/inference checkpoint (set in _run); the
        # ProvenanceCallback reads it to log input-weight provenance.
        self._input_checkpoint: str | Path | None = None
        super().__init__(callbacks=_with_default_provenance(user_cbs), **kwargs)

    def _run(
        self,
        model: pl.LightningModule,
        ckpt_path: _PATH | None = None,
        weights_only: bool | None = None,
    ) -> _EVALUATE_OUTPUT | _PREDICT_OUTPUT | None:
        # Record the checkpoint source (before any mlflow-artifacts: download)
        # so the ProvenanceCallback can log it as input-weight provenance.
        self._input_checkpoint = ckpt_path

        if isinstance(ckpt_path, str) and ckpt_path.startswith(ARTIFACTS_PREFIX):
            if not isinstance(self.logger, MLFlowLogger):
                raise ValueError("Cannot download artifacts without MLFlowLogger")

            ckpt_path = download_artifacts(
                ckpt_path,
                dst_path=ARTIFACTS_DOWNLOAD_PATH,
                tracking_uri=self.logger._tracking_uri,
            )

        return super()._run(model, ckpt_path=ckpt_path, weights_only=weights_only)

    def predict(
        self,
        model: pl.LightningModule | None = None,
        dataloaders: Any | pl.LightningDataModule | None = None,
        datamodule: pl.LightningDataModule | None = None,
        return_predictions: bool
        | None = False,  # override default due to accumulation of results
        ckpt_path: str | Path | None = None,
        weights_only: bool | None = None,
    ) -> _PREDICT_OUTPUT | None:
        return super().predict(
            model, dataloaders, datamodule, return_predictions, ckpt_path, weights_only
        )
