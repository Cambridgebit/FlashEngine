"""PoolingParams container used by the Triton embedding request path."""


class PoolingParams:
    def __init__(self, task: str = "embed", dimensions=None, **kwargs):
        self.task = task
        self.dimensions = dimensions
        for key, value in kwargs.items():
            setattr(self, key, value)
