'锁页（pinned / host-mapped）CPU 缓冲开关。'
import os
PIN_MEMORY = os.environ.get("FLASHENGINE_PIN_MEMORY", "1").strip().lower() not in (
    "0", "false", "no", "off",
)
