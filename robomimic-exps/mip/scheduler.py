"""This file contains the scheduler for the training process.

Author: Chaoyi Pan
Date: 2025-04-17
"""


class WarmupAnnealingScheduler:
    def __init__(
        self,
        max_steps,
        warmup_steps=4000,
        rampup_steps=10000,
        min_value=0.0,
        max_value=1.0,
    ):
        """Args:
        max_steps: Total number of gradient steps in training (unused, kept for compatibility)
        warmup_steps: Absolute number of steps to stay at min_value (default: 4000)
        rampup_steps: Absolute number of steps to ramp from min_value to max_value (default: 10000)
        min_value: The minimum value during warmup.
        max_value: The maximum value to reach.
        """
        self.max_steps = max_steps
        self.warmup_steps = int(warmup_steps)
        self.rampup_steps = int(rampup_steps)
        self.min_value = min_value
        self.max_value = max_value

    def __call__(self, step):
        if step < self.warmup_steps:
            return self.min_value
        elif step < self.warmup_steps + self.rampup_steps:
            # Linear ramp from min_value to max_value
            progress = (step - self.warmup_steps) / self.rampup_steps
            return progress * (self.max_value - self.min_value) + self.min_value
        else:
            return self.max_value
