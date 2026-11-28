"""Name -> factory lookup, so new implementations need no edits to existing code."""

from typing import Callable, Generic, TypeVar

T = TypeVar("T")


class Registry(Generic[T]):
    def __init__(self, kind: str) -> None:
        self.kind = kind
        self._items: dict[str, T] = {}

    def register(self, name: str) -> Callable[[T], T]:
        def add(item: T) -> T:
            self._items[name] = item
            return item

        return add

    def get(self, name: str) -> T:
        if name not in self._items:
            valid = ", ".join(self.names())
            raise ValueError(f"Unknown {self.kind} '{name}'. Valid names: {valid}")
        return self._items[name]

    def names(self) -> list[str]:
        return sorted(self._items)
