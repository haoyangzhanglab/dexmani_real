class OperationCancelled(RuntimeError):
    """本次操作未完成；确认停止且无硬故障时可保留设备会话。"""

class FeedbackUnavailable(OperationCancelled):
    """可信反馈暂不可用，由调用方按当前流程决定等待或停止。"""

class HomePathRejected(ValueError):
    """机械臂回位轨迹超出运动约束。"""

class HomeTimeout(OperationCancelled):
    """HOME 主动判定本次预算耗尽；操作未完成，仍须确认停止。"""

class CommandExpired(OperationCancelled):
    """命令未能在租约内提交；不代表设备 SDK 故障。"""

class HandCommandUnconfirmed(OperationCancelled):
    """XHand 写入未在期限内确认，或进程返回值与本次 SDK 回执不符。"""

class RobotError(RuntimeError):
    """设备或执行器失败，调用方须终止本次运行。"""
