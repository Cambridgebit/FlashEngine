'当前步的适配器路由上下文。'
_ACTIVE = None


def set_active_mask(mask):
    global _ACTIVE
    _ACTIVE = mask


def get_active_mask():
    return _ACTIVE


def clear_active_mask():
    global _ACTIVE
    _ACTIVE = None
