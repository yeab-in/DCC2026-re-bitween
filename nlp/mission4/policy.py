"""Shared online stopping policy for every model."""
import numpy as np
from text_features import CLASSES

def decode(probabilities, threshold):
    return [c for c, p in zip(CLASSES, probabilities) if p >= threshold]


class HaltPolicy:
    def __init__(self, config):
        self.config = config
        self.previous = None
        self.streak = 0

    def observe(self, step, probabilities, predictions):
        current = tuple(predictions)
        self.streak = self.streak + 1 if current == self.previous else 1
        self.previous = current
        kind = self.config['kind']
        if kind == 'end':
            return False
        if kind == 'fixed':
            return step >= self.config['step']
        if step < self.config.get('min_step', 5) or not predictions:
            return False
        confident = float(np.max(probabilities)) >= self.config['confidence']
        if kind == 'confidence':
            return confident
        if kind == 'stable':
            return confident and self.streak >= self.config['patience']
        raise ValueError(f'Unknown halt policy: {kind}')
