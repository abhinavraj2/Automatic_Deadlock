"""Parameter update rules used by the training loop."""

import numpy as np


class Optimizer:
    """Keeps optimizer state and applies one parameter update at a time."""

    def __init__(self, name: str, learning_rate: float):
        self.name = name
        self.learning_rate = learning_rate
        self.step_number = 0
        self.state = {}

    def update(self, parameters: list[np.ndarray], gradients: list[np.ndarray]) -> list[np.ndarray]:
        self.step_number += 1
        updated = []

        for index, (parameter, gradient) in enumerate(zip(parameters, gradients)):
            key = str(index)

            if self.name in {"batch_gd", "sgd", "mini_batch_gd"}:
                change = self.learning_rate * gradient

            elif self.name == "momentum":
                velocity = self.state.setdefault(key, np.zeros_like(parameter))
                velocity *= 0.9
                velocity += gradient
                self.state[key] = velocity
                change = self.learning_rate * velocity

            elif self.name == "adagrad":
                squared = self.state.setdefault(key, np.zeros_like(parameter))
                squared += gradient ** 2
                self.state[key] = squared
                change = self.learning_rate * gradient / (np.sqrt(squared) + 1e-8)

            elif self.name == "rmsprop":
                average = self.state.setdefault(key, np.zeros_like(parameter))
                average *= 0.9
                average += 0.1 * (gradient ** 2)
                self.state[key] = average
                change = self.learning_rate * gradient / (np.sqrt(average) + 1e-8)

            elif self.name == "adam":
                first = self.state.setdefault(f"m{key}", np.zeros_like(parameter))
                second = self.state.setdefault(f"v{key}", np.zeros_like(parameter))
                first *= 0.9
                first += 0.1 * gradient
                second *= 0.999
                second += 0.001 * (gradient ** 2)
                self.state[f"m{key}"] = first
                self.state[f"v{key}"] = second
                first_corrected = first / (1 - 0.9 ** self.step_number)
                second_corrected = second / (1 - 0.999 ** self.step_number)
                change = self.learning_rate * first_corrected / (np.sqrt(second_corrected) + 1e-8)

            else:
                raise ValueError(f"Unsupported optimizer: {self.name}")

            updated.append(parameter - change)

        return updated
