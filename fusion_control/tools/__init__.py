# -*- coding: utf-8 -*-
"""
FusionControl Tools Module
==========================

Provides training, optimization, and metrics utilities.
"""

from .metrics import (
    calculate_settling_time,
    calculate_overshoot,
    calculate_rise_time,
    calculate_steady_state_error,
    calculate_iae,
    calculate_ise,
    calculate_itae,
    calculate_control_effort,
    calculate_comprehensive_metrics,
    print_performance_summary,
    compare_controller_performance,
    analyze_control_performance
)

from .optimizer import get_optimizer

__all__ = [
    # Optimizer
    'get_optimizer',
    # Metrics
    'calculate_settling_time',
    'calculate_overshoot',
    'calculate_rise_time',
    'calculate_steady_state_error',
    'calculate_iae',
    'calculate_ise',
    'calculate_itae',
    'calculate_control_effort',
    'calculate_comprehensive_metrics',
    'print_performance_summary',
    'compare_controller_performance',
    'analyze_control_performance'   
]
