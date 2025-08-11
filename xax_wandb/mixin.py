"""Defines a mixin for incorporating Weights & Biases logging functionality."""

from dataclasses import dataclass
from types import TracebackType
from typing import Any, Generic, TypeVar, Self

import jax

from xax.core.conf import field
from xax.task.base import BaseTask
from xax.task.loggers.tensorboard import TensorboardLogger
from xax.task.mixins.artifacts import ArtifactsMixin
from xax.task.mixins.logger import LoggerConfig, LoggerMixin

from xax_wandb.logger import WandbLogger


@jax.tree_util.register_dataclass
@dataclass
class WandbLoggerConfig(LoggerConfig):
    wandb_project: str | None = field(
        value=None,
        help="The name of the W&B project to log to.",
    )
    wandb_entity: str | None = field(
        value=None,
        help="The W&B entity (team or user) to log to.",
    )
    wandb_name: str | None = field(
        value=None,
        help="The name of this run in W&B.",
    )
    wandb_tags: list[str] | None = field(
        value=None,
        help="List of tags for this W&B run.",
    )
    wandb_notes: str | None = field(
        value=None,
        help="Notes about this W&B run.",
    )
    wandb_log_interval_seconds: float = field(
        value=10.0,
        help="The interval between successive W&B log lines.",
    )
    wandb_mode: str | None = field(
        value="online",
        help="Mode for wandb (online, offline, or disabled).",
    )
    wandb_resume: str | bool = field(
        value=False,
        help="Whether to resume a previous run. Can be a run ID string.",
    )
    wandb_reinit: bool = field(
        value=True,
        help="Whether to allow multiple wandb.init() calls in the same process.",
    )


Config = TypeVar("Config", bound=WandbLoggerConfig)


class WandbLoggerMixin(LoggerMixin[Config], BaseTask[Config], Generic[Config]):
    """Mixin that replaces TensorboardLogger with WandbLogger.
    
    This mixin extends LoggerMixin to use Weights & Biases for experiment
    tracking instead of TensorBoard. When used, it will automatically remove
    any TensorboardLogger instances and replace them with a WandbLogger.
    """

    def __init__(self, config: Config) -> None:
        super().__init__(config)

    def set_loggers(self) -> None:
        """Sets up loggers, replacing TensorboardLogger with WandbLogger."""
        # First, call the parent to set up default loggers
        super().set_loggers()

        # Remove any TensorboardLogger instances
        self.logger.loggers = [
            logger for logger in self.logger.loggers 
            if not isinstance(logger, TensorboardLogger)
        ]
        
        # Prepare config dictionary from task config
        wandb_config = {}
        if hasattr(self.config, '__dict__'):
            # Convert config to a serializable dictionary
            wandb_config = self._config_to_dict(self.config)
        
        self.add_logger(
            WandbLogger(
                project=self.config.wandb_project,
                entity=self.config.wandb_entity,
                name=self.config.wandb_name,
                run_directory=self.exp_dir if isinstance(self, ArtifactsMixin) else None,
                config=wandb_config,
                tags=self.config.wandb_tags,
                notes=self.config.wandb_notes,
                log_interval_seconds=self.config.wandb_log_interval_seconds,
                reinit=self.config.wandb_reinit,
                resume=self.config.wandb_resume,
                mode=self.config.wandb_mode,
            )
        )
    
    def _config_to_dict(self, config: Any) -> dict[str, Any]:
        """Convert a config object to a dictionary for W&B logging.
        
        Args:
            config: The configuration object to convert.
            
        Returns:
            A dictionary representation of the config.
        """
        if hasattr(config, '__dict__'):
            result = {}
            for key, value in config.__dict__.items():
                if not key.startswith('_'):
                    # Recursively convert nested configs
                    if hasattr(value, '__dict__'):
                        result[key] = self._config_to_dict(value)
                    elif isinstance(value, (list, tuple)):
                        # Handle lists/tuples that might contain configs
                        result[key] = [
                            self._config_to_dict(item) if hasattr(item, '__dict__') else item
                            for item in value
                        ]
                    elif isinstance(value, dict):
                        # Handle dicts that might contain configs
                        result[key] = {
                            k: self._config_to_dict(v) if hasattr(v, '__dict__') else v
                            for k, v in value.items()
                        }
                    else:
                        result[key] = value
            return result
        return config

    def __enter__(self) -> Self:
        self.logger.__enter__()
        return self

    def __exit__(self, t: type[BaseException] | None, e: BaseException | None, tr: TracebackType | None) -> None:
        self.logger.__exit__(t, e, tr)
        return super().__exit__(t, e, tr)
