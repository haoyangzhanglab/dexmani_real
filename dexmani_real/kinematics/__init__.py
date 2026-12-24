"""xArm7 与 XHand 的关节约束、正向运动学和微分逆运动学。"""


class IKReferenceError(RuntimeError):
    """参考无法支持本段继续运动，调用方须终段。"""
