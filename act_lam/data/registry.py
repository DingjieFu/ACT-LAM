"""Registry for dataset-specific source and preparation plugins."""

from __future__ import annotations

import importlib
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Protocol

from .prepared_dataset import WindowSampler


class DatasetPreparationAdapter(Protocol):
    """Optional download/extract/finalize contract for one dataset."""

    def download(self, data_root: str | Path, **kwargs: Any) -> Mapping[str, Any]: ...

    def extract(self, data_root: str | Path, **kwargs: Any) -> Mapping[str, Any]: ...

    def finalize(self, data_root: str | Path, **kwargs: Any) -> Mapping[str, Any]: ...

    def validate(self, data_root: str | Path, **kwargs: Any) -> Mapping[str, Any]: ...


class DatasetEvaluationProvider(Protocol):
    """Optional sample-selection contract for dataset-specific evaluation."""

    def get_sample(self, selection: Any, **kwargs: Any) -> Any: ...


class DatasetWindowSamplerFactory(Protocol):
    """Build a dataset-specific window sampler when generic windows are insufficient."""

    def __call__(
        self,
        *,
        split: str,
        seq_len: int,
        frame_skip: int,
        window_mode: str,
        window_stride: int | None,
        seed: int,
        params: Mapping[str, Any],
    ) -> WindowSampler: ...


class DatasetPlugin(DatasetPreparationAdapter, Protocol):
    name: str
    aliases: tuple[str, ...]
    window_sampler_factory: DatasetWindowSamplerFactory | None

@dataclass(frozen=True)
class DatasetRegistration:
    name: str
    aliases: tuple[str, ...]
    preparation: DatasetPreparationAdapter
    window_sampler_factory: DatasetWindowSamplerFactory | None = None

    @property
    def plugin(self) -> DatasetPreparationAdapter:
        """Compatibility name for callers that still use ``.plugin``."""

        return self.preparation


class DatasetRegistry:
    _registrations: dict[str, DatasetRegistration] = {}
    _builtins_loaded = False

    @classmethod
    def register(
        cls,
        registration: DatasetRegistration | DatasetPlugin,
    ) -> None:
        if isinstance(registration, DatasetRegistration):
            item = registration
        else:
            item = DatasetRegistration(
                name=str(registration.name),
                aliases=tuple(getattr(registration, "aliases", ())),
                preparation=registration,
                window_sampler_factory=getattr(registration, "window_sampler_factory", None),
            )
        canonical = item.name.strip()
        if not canonical:
            raise ValueError("Dataset registration name cannot be empty")
        names = (canonical, *item.aliases)
        for name in names:
            key = str(name).strip()
            if not key:
                raise ValueError("Dataset registration aliases cannot be empty")
            existing = cls._registrations.get(key)
            if existing is not None and existing.name != canonical:
                raise ValueError(f"Dataset name is already registered: {key!r}")
            cls._registrations[key] = item

    @classmethod
    def _load_builtins(cls) -> None:
        if cls._builtins_loaded:
            return
        cls._load_named_module("ssv2")
        cls._load_named_module("rt1")
        cls._load_named_module("recon")
        cls._load_named_module("loopnav")
        cls._builtins_loaded = True

    @classmethod
    def _load_named_module(cls, name: str) -> None:
        module_name = str(name).strip()
        if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", module_name):
            raise ValueError(f"Dataset name is not a valid module name: {name!r}")
        if module_name in cls._registrations:
            return
        qualified_name = f"{__package__}.datasets.{module_name}"
        try:
            module = importlib.import_module(qualified_name)
        except ModuleNotFoundError as exc:
            if exc.name == qualified_name:
                raise ValueError(f"Unknown dataset {name!r}") from exc
            raise
        plugin = getattr(module, "PLUGIN", None)
        if plugin is None:
            plugin = getattr(module, f"{module_name.upper()}_PLUGIN", None)
        if plugin is None:
            raise ValueError(
                f"Dataset module {qualified_name!r} must expose a PLUGIN object"
            )
        cls.register(plugin)

    @classmethod
    def canonical_name(cls, name: str) -> str:
        cls._load_builtins()
        if str(name) not in cls._registrations:
            cls._load_named_module(str(name))
        try:
            return cls._registrations[str(name)].name
        except KeyError as exc:
            raise ValueError(f"Unknown dataset {name!r}") from exc

    @classmethod
    def get(cls, name: str) -> DatasetRegistration:
        cls._load_builtins()
        if str(name) not in cls._registrations:
            cls._load_named_module(str(name))
        try:
            return cls._registrations[str(name)]
        except KeyError as exc:
            raise ValueError(f"Unknown dataset {name!r}") from exc

    @classmethod
    def names(cls) -> tuple[str, ...]:
        cls._load_builtins()
        return tuple(sorted({item.name for item in cls._registrations.values()}))


__all__ = [
    "DatasetEvaluationProvider",
    "DatasetPlugin",
    "DatasetPreparationAdapter",
    "DatasetRegistration",
    "DatasetRegistry",
    "DatasetWindowSamplerFactory",
]
