"""LoRARequest container compatible with the Triton vLLM backend."""

from dataclasses import dataclass


@dataclass
class LoRARequest:
    lora_name: str
    lora_int_id: int
    lora_path: str = ""
    lora_local_path: str = ""
    long_lora_max_len: int | None = None
    base_model_name: str | None = None
    tensorizer_config_dict: dict | None = None

    def __init__(
        self,
        lora_name,
        lora_int_id,
        lora_path="",
        *,
        lora_local_path="",
        long_lora_max_len=None,
        base_model_name=None,
        tensorizer_config_dict=None,
        **kwargs,
    ):
        self.lora_name = str(lora_name)
        self.lora_int_id = int(lora_int_id)
        self.lora_path = str(lora_path or lora_local_path or "")
        self.lora_local_path = str(lora_local_path or lora_path or "")
        self.long_lora_max_len = long_lora_max_len
        self.base_model_name = base_model_name
        self.tensorizer_config_dict = tensorizer_config_dict
        for key, value in kwargs.items():
            setattr(self, key, value)
