class IKReferenceError(RuntimeError):
    """参考无法支持本段继续运动，调用方须终段。"""

class IKTargetRejected(ValueError):
    """目标不可达或本步无进展，遥操作可在保持后重新建锚。"""

def build_ik(config):
    # 关节策略和离线数据处理无需加载 Pink 与 QP 求解器。
    from dexmani_real.kinematics.differential_ik import DifferentialIK

    return DifferentialIK(config)
