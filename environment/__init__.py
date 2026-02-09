"""
PreciseVLA Environment Package
----------------------------
This package provides components for robotic visual learning and automation.
"""

__version__ = '0.1.0'

from .environment import XARM_Env
from .robot import XArm
from .camera import RealSenseCamera
from .sam2 import *

# Define public API
__all__ = [
    'XARM_Env',
    'XArm',
    'RealSenseCamera',
]