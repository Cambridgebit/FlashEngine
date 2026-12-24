"""Small vLLM utility subset."""

import uuid


def random_uuid() -> str:
    return uuid.uuid4().hex
