# Copyright @2025 ENN Energy(enn.cn)
#
# @author: FusionControl Team
# @date: 2026/01/19
# @maintainer: zhangyapenge@enn.cn
#
"""
Control System Performance Metrics

控制系统性能评估指标
====================

This module provides a collection of performance metrics and analysis tools
for control systems, including time-domain indices, error integrals, and
summary/comparison helpers.

本模块提供控制系统性能评估的指标与分析工具，覆盖时域指标、误差积分指标与
性能对比分析等常见场景。

Included metrics and helpers:
- Time-domain performance indices (settling time, overshoot, rise time).
- Integral error metrics (IAE, ISE, ITAE).
- Control effort metrics and comparison helpers.

Example:
    Prepare example data::

        import numpy as np

        t = np.linspace(0.0, 1.0, 101)
        targets = 1.0
        observations = 1.0 - np.exp(-5.0 * t)
        actions = 0.2 * np.sin(2 * np.pi * t)

        results_list = [
            {
                "task_name": "demo_ctrl",
                "performance": {
                    "target_0": {
                        "final_error": 0.01,
                        "settling_time": 0.12,
                        "overshoot": 3.0,
                        "iae": 0.5,
                        "ise": 0.3,
                        "itae": 0.2,
                        "total_variation": 1.5,
                        "steady_state_error": 0.01,
                        "total_reward": 0.0,
                    }
                },
            }
        ]

    calculate_final_error::

        err = calculate_final_error(observations, targets)

    calculate_settling_time::

        ts = calculate_settling_time(observations, targets, dt=0.01, tolerance=0.05)

    calculate_overshoot::

        ov = calculate_overshoot(observations, targets)

    calculate_overshoot_time::

        tov = calculate_overshoot_time(observations, targets, dt=0.01)

    calculate_rise_time::

        tr = calculate_rise_time(observations, targets, dt=0.01, start_percent=0.1, end_percent=0.9)

    calculate_steady_state_error::

        sse = calculate_steady_state_error(observations, targets, steady_start_ratio=0.8)

    calculate_iae::

        iae = calculate_iae(observations, targets, dt=0.01)

    calculate_ise::

        ise = calculate_ise(observations, targets, dt=0.01)

    calculate_itae::

        itae = calculate_itae(observations, targets, dt=0.01)

    calculate_control_effort::

        effort = calculate_control_effort(observations, targets, actions, dt=0.01)

    calculate_comprehensive_metrics::

        metrics = calculate_comprehensive_metrics(observations, targets, actions, dt=0.01)

    default_objective_fn::

        score = default_objective_fn({"target_0": metrics})

    print_performance_summary::

        print_performance_summary(results_list, metrics_to_show=["final_error", "overshoot"])

    compare_controller_performance::

        best = compare_controller_performance(results_list, metrics_to_compare=["iae", "ise"])

    analyze_control_performance::

        report = analyze_control_performance(observations, actions, targets, dt=0.01, verbose=True)
"""

import numpy as np
from typing import Dict, List, Any, Optional, Union, Tuple
import scipy.integrate as integrate
from numpy import ndarray
from ..utils.logger import init_logger

logger = init_logger(__name__, log_style="simple")

def calculate_final_error(
    observations: np.ndarray,
    targets: Union[float, np.ndarray],
    actions: Optional[np.ndarray] = None,
    dt: float = 0.01,
) -> float:
    """Calculate final-step error norm.

    计算末端误差范数。

    Args:
        observations (np.ndarray): Output time series.
        targets (Union[float, np.ndarray]): Target value(s).
        actions (Optional[np.ndarray]): Control inputs (unused).
        dt (float): Sample interval (unused).

    Returns:
        float: Final-step error norm.
    """
    return np.linalg.norm(observations[-1] - targets)

def calculate_settling_time(
    observations: np.ndarray,
    targets: Union[float, np.ndarray],
    actions: Optional[np.ndarray] = None,
    dt: float = 0.01,
    tolerance: float = 0.05,
) -> float:
    """Calculate settling time.

    计算调节时间（settling time）。
    
    调节时间是指系统响应进入并保持在目标值±tolerance范围内的时间。
    当MIMO系统中任一维度未稳定时，则整个系统视为未稳定。

    Args:
        observations (np.ndarray): Output series (n_steps, n_dims) or (n_steps,).
        targets (Union[float, np.ndarray]): Target value(s).
        actions (Optional[np.ndarray]): Control inputs (unused).
        dt (float): Sample interval.
        tolerance (float): Tolerance ratio.
        
    Returns:
        float: Settling time in seconds, inf if not settled.
    """
    try:
        np.broadcast_shapes(np.shape(observations), np.shape(targets))
    except ValueError as e:
        raise ValueError(f"Observations (shape {np.shape(observations)}) and targets (shape {np.shape(targets)}) are not broadcast-compatible. Details: {e}")

    errors = targets - observations
    if errors.ndim == 1:
        errors = errors.reshape(-1, 1) # 统一为2D

    # 容差带绝对值
    error_bound = np.abs(targets) * tolerance

    # 检查每个时间步是否有任何维度的误差超出容差带
    is_unsettled_per_step = np.any(np.abs(errors) > error_bound, axis=1)

    # 查找所有不稳定点的时间索引
    unsettled_indices = np.where(is_unsettled_per_step)[0]

    # 如果没有任何点不稳定，说明从一开始就在容差带内，调节时间为0
    if len(unsettled_indices) == 0:
        return 0.0

    # 最后一个不稳定点的时间索引
    last_unsettled_idx = unsettled_indices[-1]

    # 如果最后一个点仍然不稳定，则认为系统未稳定
    if last_unsettled_idx == len(observations) - 1:
        return float('inf')

    # 调节时间是最后一个不稳定点之后的一个采样时间点
    return (last_unsettled_idx + 1) * dt


def calculate_overshoot(
    observations: np.ndarray,
    targets: Union[float, np.ndarray],
    actions: Optional[np.ndarray] = None,
    dt: Optional[float] = None
) -> float:
    """Calculate overshoot percentage.

    计算超调量百分比。
    
    超调量是指系统响应超过目标值的最大程度，以百分比表示。
    对于MIMO系统，返回所有维度中最大的超调量。
    
    Args:
        observations (np.ndarray): Output time series.
        targets (Union[float, np.ndarray]): Target value(s).
        actions (Optional[np.ndarray]): Control inputs (unused).
        dt (Optional[float]): Sample interval (unused).
        
    Returns:
        float: Overshoot percentage.
    """
    # 确保obs和target是numpy数组以便广播
    obs_arr = np.atleast_1d(observations)
    target_arr = np.atleast_1d(targets)

    # 如果观测值是空的，无法计算，返回0
    if obs_arr.size == 0:
        logger.warning("Observations array is empty, cannot calculate overshoot. Returning 0.")
        return 0.0

    # 计算向上和向下的最大偏离值
    overshoot_val = np.maximum(0., np.max(obs_arr, axis=0) - target_arr)
    undershoot_val = np.maximum(0., target_arr - np.min(obs_arr, axis=0))

    # 根据初始值判断是上升还是下降过程
    initial_val = obs_arr[0]
    is_rising = initial_val < target_arr
    is_falling = initial_val > target_arr

    # 对于上升过程，我们只关心overshoot
    # 对于下降过程，我们只关心undershoot
    # 如果初始值就在目标上，可能存在振荡，取两者最大值
    peak_deviation = np.where(is_rising, overshoot_val,
                              np.where(is_falling, undershoot_val,
                                       np.maximum(overshoot_val, undershoot_val)))
    
    # 避免除以零
    # 如果target为0，超调量为峰值绝对值；否则为百分比
    abs_target = np.abs(target_arr)
    
    # 为了避免除零警告，我们创建一个安全的除数。
    # 当abs_target接近零时，我们用1替换它，因为最终结果不会使用这个除法路径。
    safe_abs_target = np.where(abs_target > 1e-9, abs_target, 1)
    
    # 使用安全的除数进行计算，这样就不会产生警告
    percent_val = (peak_deviation / safe_abs_target) * 100
    direct_val = peak_deviation * 100 # 如果目标是0, 直接乘以100

    # 仍然使用原始的abs_target来选择正确的计算结果
    overshoot_percent = np.where(
        abs_target > 1e-9, 
        percent_val,
        direct_val
    )
    
    # 返回所有维度中最大的超调量
    return np.max(overshoot_percent)


def calculate_overshoot_time(
    observations: np.ndarray,
    targets: Union[float, np.ndarray],
    actions: Optional[np.ndarray] = None,
    dt: float = 0.01
) -> float:
    """Calculate overshoot time.

    计算超调时间（Overshoot Time）。
    
    超调时间是指系统响应达到其峰值（最大值）所需要的时间。
    对于MIMO系统，返回所有维度中发生最晚（即最大）的那个时间点。

    Args:
        observations (np.ndarray): Output time series.
        targets (Union[float, np.ndarray]): Target value(s).
        actions (Optional[np.ndarray]): Control inputs (unused).
        dt (float): Sample interval.
        
    Returns:
        float: Overshoot time in seconds, 0 if none.
    """
    obs_arr = np.atleast_1d(observations)
    # 强制将target转换为扁平的一维数组，以简化后续处理
    target_arr = np.atleast_1d(targets).flatten()

    if obs_arr.ndim == 1:
        obs_arr = obs_arr.reshape(-1, 1)

    if obs_arr.size == 0:
        return 0.0

    num_dims = obs_arr.shape[1]
    peak_times = []

    for i in range(num_dims):
        obs_dim = obs_arr[:, i]
        # 如果target是MIMO，则使用对应的target；如果是SISO，则广播使用唯一的target
        target_dim = target_arr[i] if i < len(target_arr) else target_arr[0]
        
        # 确定是否存在超调
        if target_dim > 0 and np.any(obs_dim > target_dim):
            peak_index = np.argmax(obs_dim)
        elif target_dim < 0 and np.any(obs_dim < target_dim):
            peak_index = np.argmin(obs_dim)
        elif target_dim == 0 and np.any(obs_dim != 0):
             peak_index = np.argmax(np.abs(obs_dim))
        else: # 无超调
            peak_index = -1

        if peak_index != -1:
            peak_times.append(peak_index * dt)
    
    return max(peak_times) if peak_times else 0.0


def calculate_rise_time(
    observations: np.ndarray, 
    targets: Union[float, np.ndarray], 
    actions: Optional[np.ndarray] = None,
    dt: float = 0.01,
    start_percent: float = 0.1, 
    end_percent: float = 0.9
) -> float:
    """Calculate rise time.

    计算上升时间（rise time）。
    
    上升时间是指系统响应从目标值的start_percent上升到end_percent所需的时间。
    对于MIMO系统，返回所有维度中最慢（即最大）的上升时间。
    
    Args:
        observations (np.ndarray): Output time series.
        targets (Union[float, np.ndarray]): Target value(s).
        actions (Optional[np.ndarray]): Control inputs (unused).
        dt (float): Sample interval.
        start_percent (float): Start ratio.
        end_percent (float): End ratio.
        
    Returns:
        float: Rise time in seconds, inf if not computable.
    """
    obs_arr = np.atleast_1d(observations)
    target_arr = np.atleast_1d(targets).flatten()

    if obs_arr.ndim == 1:
        obs_arr = obs_arr.reshape(-1, 1)

    if obs_arr.size == 0:
        return float('inf')

    num_dims = obs_arr.shape[1]
    rise_times = []

    for i in range(num_dims):
        obs_dim = obs_arr[:, i]
        target_dim = target_arr[i] if i < len(target_arr) else target_arr[0]
        
        # 假设响应是从初始值向目标值移动
        initial_val = obs_dim[0]
        
        # 处理目标值为0或正负不同的情况
        if np.isclose(target_dim, initial_val):
             start_value = initial_val + (target_dim - initial_val) * start_percent
             end_value = initial_val + (target_dim - initial_val) * end_percent
        else:
            start_value = initial_val + (target_dim - initial_val) * start_percent
            end_value = initial_val + (target_dim - initial_val) * end_percent

        # 确定是上升还是下降过程
        is_rising = target_dim > initial_val

        # 找到第一次穿过start_value的时间
        start_indices = np.where(obs_dim >= start_value if is_rising else obs_dim <= start_value)[0]
        if len(start_indices) == 0:
            continue # 如果连起始点都未达到，则无法计算此维度的上升时间
        start_idx = start_indices[0]
        
        # 从start_idx开始，找到第一次穿过end_value的时间
        end_indices = np.where(obs_dim[start_idx:] >= end_value if is_rising else obs_dim[start_idx:] <= end_value)[0]
        if len(end_indices) == 0:
            continue # 如果未达到结束点，则无法计算
        end_idx = end_indices[0] + start_idx

        rise_times.append((end_idx - start_idx) * dt)

    return max(rise_times) if rise_times else float('inf')


def calculate_steady_state_error(
    observations: np.ndarray,
    targets: Union[float, np.ndarray],
    actions: Optional[np.ndarray] = None,
    dt: Optional[float] = None,
    steady_start_ratio: float = 0.8
) -> float:
    """Calculate steady-state error.

    计算稳态误差。
    
    稳态误差是指系统在稳态时的输出与目标值之间的差值。
    
    Args:
        observations (np.ndarray): Output time series.
        targets (Union[float, np.ndarray]): Target value(s).
        actions (Optional[np.ndarray]): Control inputs (unused).
        dt (Optional[float]): Sample interval (unused).
        steady_start_ratio (float): Ratio where steady state starts.
        
    Returns:
        float: Steady-state error (mean for MIMO).
    """
    try:
        np.broadcast_shapes(np.shape(observations), np.shape(targets))
    except ValueError as e:
        raise ValueError(f"Observations (shape {np.shape(observations)}) and targets (shape {np.shape(targets)}) are not broadcast-compatible. Details: {e}")

    if len(observations) == 0:
        return float('inf')
    
    obs_2d = observations if observations.ndim == 2 else observations.reshape(-1, 1)
    steady_start_idx = int(len(obs_2d) * steady_start_ratio)
    steady_values = obs_2d[steady_start_idx:, :]
    
    if steady_values.shape[0] == 0:
        return float('inf')
    
    steady_state_value = np.mean(steady_values, axis=0)
    error = np.abs(targets - steady_state_value)
    return np.mean(error)


def calculate_iae(
    observations: np.ndarray,
    targets: Union[float, np.ndarray],
    actions: Optional[np.ndarray] = None,
    dt: float = 0.01
) -> float:
    """Calculate integral absolute error (IAE).

    计算积分绝对误差（Integral Absolute Error, IAE）。
    
    $IAE = \\int |e(t)| \\, dt$
    
    Args:
        observations (np.ndarray): Output time series.
        targets (Union[float, np.ndarray]): Target value(s).
        actions (Optional[np.ndarray]): Control inputs (unused).
        dt (float): Sample interval.
        
    Returns:
        float: IAE value.
    """
    try:
        np.broadcast_shapes(np.shape(observations), np.shape(targets))
    except ValueError as e:
        raise ValueError(f"Observations (shape {np.shape(observations)}) and targets (shape {np.shape(targets)}) are not broadcast-compatible. Details: {e}")

    errors = targets - observations
    if len(errors) == 0:
        return 0.0
    
    abs_errors = np.abs(errors.flatten())
    return integrate.simpson(abs_errors, dx=dt)


def calculate_ise(
    observations: np.ndarray,
    targets: Union[float, np.ndarray],
    actions: Optional[np.ndarray] = None,
    dt: float = 0.01
) -> float:
    """Calculate integral square error (ISE).

    计算积分平方误差（Integral Square Error, ISE）。
    
    $ISE = \\int e(t)^2 \\, dt$
    
    Args:
        observations (np.ndarray): Output time series.
        targets (Union[float, np.ndarray]): Target value(s).
        actions (Optional[np.ndarray]): Control inputs (unused).
        dt (float): Sample interval.
        
    Returns:
        float: ISE value.
    """
    try:
        np.broadcast_shapes(np.shape(observations), np.shape(targets))
    except ValueError as e:
        raise ValueError(f"Observations (shape {np.shape(observations)}) and targets (shape {np.shape(targets)}) are not broadcast-compatible. Details: {e}")

    errors = targets - observations
    if len(errors) == 0:
        return 0.0
    
    squared_errors = np.square(errors.flatten())
    return integrate.simpson(squared_errors, dx=dt)


def calculate_itae(
    observations: np.ndarray,
    targets: Union[float, np.ndarray],
    actions: Optional[np.ndarray] = None,
    dt: float = 0.01
) -> float:
    """Calculate integral time absolute error (ITAE).

    计算积分时间绝对误差（Integral Time Absolute Error, ITAE）。
    
    $ITAE = \\int t |e(t)| \\, dt$
    
    Args:
        observations (np.ndarray): Output time series.
        targets (Union[float, np.ndarray]): Target value(s).
        actions (Optional[np.ndarray]): Control inputs (unused).
        dt (float): Sample interval.
        
    Returns:
        float: ITAE value.
    """
    try:
        np.broadcast_shapes(np.shape(observations), np.shape(targets))
    except ValueError as e:
        raise ValueError(f"Observations (shape {np.shape(observations)}) and targets (shape {np.shape(targets)}) are not broadcast-compatible. Details: {e}")

    errors = targets - observations
    if len(errors) == 0:
        return 0.0
    
    abs_errors = np.abs(errors.flatten())
    time_vector = np.arange(len(abs_errors)) * dt
    weighted_errors = time_vector * abs_errors
    
    return integrate.simpson(weighted_errors, dx=dt)


def calculate_control_effort(
    observations: Optional[np.ndarray],
    targets: Optional[Union[float, np.ndarray]],
    actions: np.ndarray, 
    dt: float = 0.01
) -> Dict[str, float]:
    """Calculate control effort metrics.

    计算控制努力相关指标。
    
    Args:
        observations (Optional[np.ndarray]): Output series (unused).
        targets (Optional[Union[float, np.ndarray]]): Target value(s) (unused).
        actions (np.ndarray): Control input series.
        dt (float): Sample interval.
        
    Returns:
        Dict[str, float]: Control effort metrics.
    """
    if len(actions) == 0:
        return {
            'total_variation': 0.0,
            'max_control': 0.0,
            'mean_control': 0.0,
            'rms_control': 0.0,
            'control_energy': 0.0,
            'max_control_change': 0.0,
            'zero_crossings': 0.0 
        }
    
    actions_flat = actions.flatten()
    
    # 总变化量（Total Variation）
    total_variation = np.sum(np.abs(np.diff(actions_flat)))
    
    # 最大控制量
    max_control = np.max(np.abs(actions_flat))
    
    # 平均控制量
    mean_control = np.mean(np.abs(actions_flat))
    
    # RMS控制量
    rms_control = np.sqrt(np.mean(np.square(actions_flat)))
    
    # 控制能量
    control_energy = integrate.simpson(np.square(actions_flat), dx=dt)
    
    #最大控制变化量
    if len(actions_flat) > 1:
        control_changes = np.abs(np.diff(actions_flat)) / dt  # 变化率 = Δu/Δt
        max_control_change = np.max(control_changes)
    else:
        max_control_change = 0.0

    #动作过零次数    
    zero_crossings = 0
    if len(actions_flat) > 1:
        # 检测相邻元素符号变化（过零）
        # 注意：当元素为0时，需特殊处理以避免误判
        non_zero_indices = np.where(actions_flat != 0)[0]
        if len(non_zero_indices) > 1:
            # 只考虑非零元素的符号变化
            signs = np.sign(actions_flat[non_zero_indices])
            zero_crossings = np.sum(np.abs(np.diff(signs)) > 0)

    return {
        'total_variation': total_variation,
        'max_control': max_control,
        'mean_control': mean_control,
        'rms_control': rms_control,
        'control_energy': control_energy,
        'max_control_change': max_control_change,
        'zero_crossings': zero_crossings 
    }



def calculate_comprehensive_metrics(
    observations: np.ndarray,
    targets: Union[float, np.ndarray],
    actions: np.ndarray,
    dt: float = 0.01
) -> Dict[str, float]:
    """Calculate comprehensive metrics.

    计算综合性能指标。
    
    Args:
        observations (np.ndarray): Output time series.
        targets (Union[float, np.ndarray]): Target value(s).
        actions (np.ndarray): Control input series.
        dt (float): Sample interval.
        
    Returns:
        Dict[str, float]: Metrics dictionary.
    """
    metrics = {}
    
    # 时域性能指标
    metrics['final_error'] = calculate_final_error(observations, targets, actions, dt=dt)
    metrics['settling_time'] = calculate_settling_time(observations, targets, actions, dt=dt)
    metrics['overshoot'] = calculate_overshoot(observations, targets, actions, dt=dt)
    metrics['overshoot_time'] = calculate_overshoot_time(observations, targets, actions, dt=dt)
    metrics['rise_time'] = calculate_rise_time(observations, targets, actions, dt=dt)
    metrics['steady_state_error'] = calculate_steady_state_error(observations, targets, actions, dt=dt)
    
    # 误差积分指标
    metrics['iae'] = calculate_iae(observations, targets, actions, dt=dt)
    metrics['ise'] = calculate_ise(observations, targets, actions, dt=dt)
    metrics['itae'] = calculate_itae(observations, targets, actions, dt=dt)
    
    # 控制努力指标
    control_metrics = calculate_control_effort(observations, targets, actions, dt)
    metrics.update(control_metrics)
    
    return metrics


def default_objective_fn(metrics: Dict[str, Any], target_index: Optional[int] = None) -> float:
    """Default objective function for scoring metrics.

    默认的目标函数，它根据性能指标计算一个加权分数。
    分数越低，表示性能越好。
    可以根据指定的 output_indices 对特定维度的指标进行评估。

    Args:
        metrics (Dict[str, Any]): Metrics dictionary.
        target_index (Optional[int]): Target index (optional).

    Returns:
        float: Objective score.
    """
    weights = {
        'final_error': 0.3, 'settling_time': 0.25, 'overshoot': 0.2, 'iae': 0.15, 'total_variation': 0.1
    }
    norm_factors = {
        'settling_time': 10.0, 'overshoot': 100.0, 'iae': 10.0, 'total_variation': 10.0, 'final_error': 1.0
    }
    
    total_score = 0.0

    # Determine which dimensions to evaluate
    if target_index is not None:
        target_metrics = metrics[f"target_{target_index}"]
    else:
        target_metrics = metrics["target_0"]

    for key, weight in weights.items():
        metric_val = target_metrics.get(key)
        if metric_val is None: continue
        
        normalized_val = metric_val / norm_factors.get(key, 1.0)
        total_score += weight * normalized_val

    return total_score


def print_performance_summary(results_list: List[Dict[str, Any]], 
                              metrics_to_show: Optional[List[str]] = None):
    """Print a performance summary table.

    打印性能对比摘要表格。
    
    Args:
        results_list (List[Dict[str, Any]]): Result list.
        metrics_to_show (List[str], optional): Metrics to show.

    Returns:
        None: This function does not return a value.
    """
    if not results_list:
        logger.info("没有可显示的结果")
        return
    
    if metrics_to_show is None:
        metrics_to_show = ['final_error', 'settling_time', 'overshoot', 'total_reward']
    
    logger.info("\n" + "="*100)
    logger.info("🏆 控制器性能对比摘要")
    logger.info("="*100)
    
    # 构建表头
    headers = ["配置名称"] + [metric.replace('_', ' ').title() for metric in metrics_to_show]
    header_line = f"{headers[0]:<20}"
    for header in headers[1:]:
        header_line += f"{header:<15}"
    logger.info(header_line)
    logger.info("-" * 100)
    
    # 打印每个结果
    for results in results_list:
        task_name = results.get('task_name', 'Unknown')
        perf = results.get('performance', {})
        line = f"{task_name:<20}"

        for target_name, target_metrics in perf.items():
            line += f"{target_name:<20}"
            for metric in metrics_to_show:
                value = target_metrics.get(metric, 0.0)
                if isinstance(value, float):
                    if metric in ['settling_time', 'rise_time']:
                        line += f"{value:<15.3f}"
                    elif metric in ['overshoot']:
                        line += f"{value:<15.2f}"
                    elif metric in ['final_error', 'steady_state_error']:
                        line += f"{value:<15.4f}"
                    else:
                        line += f"{value:<15.2f}"
                else:
                    line += f"{str(value):<15}"
        logger.info(line)


def compare_controller_performance(
    results_list: List[Dict[str, Any]], 
    metrics_to_compare: Optional[List[str]] = None,
) -> Dict[str, Dict[str, str]]:
    """Compare controllers and return the best ones.

    比较多个控制器的性能并返回最佳控制器。
    该函数支持对多目标评估结果的分析。

    Args:
        results_list (List[Dict[str, Any]]): Result list.
        metrics_to_compare (Optional[List[str]]): Metrics to compare.

    Returns:
        Dict[str, Dict[str, str]]: Nested mapping {target: {metric: best_controller}}.
    """
    if not results_list:
        return {}

    if metrics_to_compare is None:
        metrics_to_compare = [
            'final_error', 'settling_time', 'overshoot', 'steady_state_error',
            'iae', 'ise', 'itae', 'total_variation'
        ]

    # 结构: {metric: {target: (best_controller, best_value)}}
    best_performers = {metric: {} for metric in metrics_to_compare}

    # 单次遍历所有结果，更新每个指标的最佳表现
    for result in results_list:
        controller_name = result.get('task_name', 'Unknown')
        perf_data = result.get('performance', {})

        for target_name, metrics in perf_data.items():
            for metric_name, value in metrics.items():
                if metric_name not in metrics_to_compare:
                    continue

                # 如果当前控制器是第一个，或者比记录的最佳值更好，则更新
                current_best_val = best_performers[metric_name].get(target_name, (None, float('inf')))[1]
                if value < current_best_val:
                    best_performers[metric_name][target_name] = (controller_name, value)

    # --- 按目标重构结果，以便打印和返回 ---
    # 结构: {target: {metric: (controller, value)}}
    results_by_target = {}
    for metric_name, target_bests in best_performers.items():
        for target_name, (controller, value) in target_bests.items():
            if target_name not in results_by_target:
                results_by_target[target_name] = {}
            results_by_target[target_name][metric_name] = (controller, value)

    # 格式化输出并准备最终返回的字典
    logger.info("\n" + "=" * 80)
    logger.info("🥇 各项指标最佳控制器 (按目标分组)")
    logger.info("=" * 80)
    
    final_best_controllers = {}
    
    # 按目标名称排序，以获得一致的输出
    for target_name, metric_bests in sorted(results_by_target.items()):
        logger.info(f"--- 目标: {target_name} ---")
        final_best_controllers[target_name] = {}
        # 按指标名称排序
        for metric_name, (best_controller, best_value) in sorted(metric_bests.items()):
            if best_controller is not None:
                final_best_controllers[target_name][metric_name] = (best_controller, best_value)
                metric_title = metric_name.replace('_', ' ').title()
                logger.info(f"  - {metric_title:<25}: {best_controller:<20} (值: {best_value:.4f})")

    return final_best_controllers

def analyze_control_performance(
    observations: np.ndarray,
    actions: np.ndarray,
    targets: Union[float, np.ndarray],
    dt: float = 0.01,
    verbose: bool = True
) -> Dict[str, float]:
    """Analyze performance for a single controller.

    分析单个控制器的性能。
    
    Args:
        observations (np.ndarray): Output time series.
        actions (np.ndarray): Control input series.
        targets (Union[float, np.ndarray]): Target value(s).
        dt (float): Sample interval.
        verbose (bool): Whether to print details.
        
    Returns:
        Dict[str, float]: Metrics dictionary.
    """
    
    metrics = calculate_comprehensive_metrics(
        observations, targets, actions, dt
    )
    
    if verbose:
        logger.info("\n" + "="*60)
        logger.info("📊 控制性能分析报告")
        logger.info("="*60)
        # print(f"目标值: {targets:.3f}")   
        logger.info(f"仿真时长: {len(observations) * dt:.2f} 秒")
        logger.info(f"采样点数: {len(observations)}")
        logger.info("\n时域性能指标:")
        logger.info(f"  调节时间: {metrics['settling_time']:.3f} 秒")
        logger.info(f"  超调量: {metrics['overshoot']:.2f} %")
        logger.info(f"  超调时间: {metrics['overshoot_time']:.3f} 秒")
        logger.info(f"  上升时间: {metrics['rise_time']:.3f} 秒")
        logger.info(f"  稳态误差: {metrics['steady_state_error']:.4f}")
        logger.info("\n误差积分指标:")
        logger.info(f"  IAE: {metrics['iae']:.4f}")
        logger.info(f"  ISE: {metrics['ise']:.4f}")
        logger.info(f"  ITAE: {metrics['itae']:.4f}")
        logger.info("\n控制努力指标:")
        logger.info(f"  最大控制量: {metrics['max_control']:.3f}")
        logger.info(f"  平均控制量: {metrics['mean_control']:.3f}")
        logger.info(f"  RMS控制量: {metrics['rms_control']:.3f}")
        logger.info(f"  控制能量: {metrics['control_energy']:.3f}")
        logger.info(f"  总变化量: {metrics['total_variation']:.3f}")
        logger.info(f"  最大控制变化量: {metrics['max_control_change']:.3f}")
        logger.info(f"  动作过零次数: {metrics['zero_crossings']:.3f}")

    return metrics 
