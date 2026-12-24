"""数据边界校验。"""


def require(valid, message):
    if not valid:
        raise ValueError(message)
