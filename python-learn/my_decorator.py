import functools
from typing import Callable


def log(func: Callable):
    @functools.wraps(func)
    def wrapper(*args, **kwargs):
        print(f"Calling {func.__name__} with args={args}, kwargs={kwargs}")
        result = func(*args, **kwargs)
        print(f"{func.__name__} returned {result}")
        return result

    return wrapper


def __main__():
    @log
    def add(a, b):
        """Add two numbers."""
        return a + b

    result = add(3, 5)
    print(f"name: {add.__name__}")
    print(f"__name__ of add: {add.__doc__}")
    print(f"Result: {result}")


if __name__ == "__main__":
    __main__()
