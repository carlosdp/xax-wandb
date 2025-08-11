# xax-wandb

Weights & Biases logger support for [xax](https://github.com/kscalelabs/xax), the K-Scale experimentation library backing [ksim](https://github.com/kscalelabs/ksim) for humanoid RL learning.

## Install

`uv add xax-wandb`

or

`pip install xax-wandb`

## Usage

Make sure you have `WANDB_API_KEY` in your environment, or otherwise authenticate `wandb`.

```python
from xax_wandb import WandbLoggerConfig, WandbLoggerMixin
# in your training code
@dataclass
class WalkingConfig(ksim.PPOConfig, WandbLoggerConfig):
    """Your config for a humanoid walking task."""

    # ...


# IMPORTANT: The Wandb mixin *must* come before PPOTask (or whichever task class you are using)
class WalkingTask(WandbLoggerMixin[Config], ksim.PPOTask[Config], Generic[Config]):
    # ...
```

## License

This repository is dual-licensed with your choice of either MIT or Apache 2.0.
