"""
foa-vapf-agv: Companion Simulation & Benchmark Package
Fractional-Order Adaptive Vortex Potential Field for Ackermann Autonomous Ground Vehicles.
Status: Pre-publication research code & experimental dataset (manuscript under peer review).
"""

from .robot_model import AckermannRobot, DynamicAckermannRobot
from .apf_planners import (
    Obstacle,
    gl_diff_coeffs,
    UnifiedFOAVAPF,
    ClassicalAPF,
    ImprovedAPF,
    FractionalAPF,
    VAPFNoLock,
    FOA_VAPF,
)
from .sota_planners import VectorizedAckermannDWA, AckermannCBFQP, AckermannNMPC
from . import environments

__all__ = [
    "AckermannRobot",
    "DynamicAckermannRobot",
    "Obstacle",
    "gl_diff_coeffs",
    "UnifiedFOAVAPF",
    "ClassicalAPF",
    "ImprovedAPF",
    "FractionalAPF",
    "VAPFNoLock",
    "FOA_VAPF",
    "VectorizedAckermannDWA",
    "AckermannCBFQP",
    "AckermannNMPC",
    "environments",
]
