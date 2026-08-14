"""Minimal shared agent contract — deliberately thin, not a heavyweight framework."""
from abc import ABC, abstractmethod


class BaseAgent(ABC):
    name: str = "BaseAgent"

    @abstractmethod
    def run(self, *args, **kwargs) -> dict:
        raise NotImplementedError
