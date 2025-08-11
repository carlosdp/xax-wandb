from importlib.metadata import version, PackageNotFoundError

try:
    __version__ = version(__name__)
except PackageNotFoundError:
    __version__ = "0.0.0"


from xax_wandb.logger import WandbLogger
from xax_wandb.mixin import WandbLoggerMixin, WandbLoggerConfig

__all__ = [
    "WandbLogger",
    "WandbLoggerMixin",
    "WandbLoggerConfig",
]
