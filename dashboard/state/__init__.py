"""
State Module

Contains state management components.
"""

from .global_state import global_state
from .stores import create_stores

__all__ = ['global_state', 'create_stores']
