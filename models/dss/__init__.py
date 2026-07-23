"""
models/dss/__init__.py
Domain Semantic Skills package.

Quick access:
    from models.dss import get_dss, list_domains
    dss = get_dss('traffic')   # or 'energy', 'meteorology', 'mobile'
"""

from .base_dss import (
    BaseDSS,
    get_dss,
    list_domains,
    register_dss,
    EXPERT_D, EXPERT_A, EXPERT_H, EXPERT_L, EXPERT_G,
    NUM_EXPERTS, EXPERT_NAMES,
)

__all__ = [
    "BaseDSS", "get_dss", "list_domains", "register_dss",
    "EXPERT_D", "EXPERT_A", "EXPERT_H", "EXPERT_L", "EXPERT_G",
    "NUM_EXPERTS", "EXPERT_NAMES",
]
