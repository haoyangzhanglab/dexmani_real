class IKReferenceError(RuntimeError):
    """参考无法支持本段继续运动，调用方须终段。"""


class IKTargetRejected(ValueError):
    """目标不可达或本步无进展，遥操作可在保持后重新建锚。"""
