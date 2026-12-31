import numpy as np

def smoothing_gain(error, dt_s, min_cutoff_hz, beta):
    """按残差和相邻源样本间隔计算一阶低通增益，支持标量和逐指数组。"""
    return -np.expm1(-2 * np.pi * dt_s * (min_cutoff_hz + beta * error))
