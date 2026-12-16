"""fotosfy-growth-lab: measurement and budget-allocation playbook for a photo app (simulated data)."""

from .simulator import (
    DEFAULT_CHANNELS,
    DEFAULT_COUNTRIES,
    ChannelParams,
    CountryParams,
    GeoHoldout,
    SimulationConfig,
    SimulationResult,
    geometric_adstock,
    hill,
    simulate,
    true_response_curve,
)

__all__ = [
    "DEFAULT_CHANNELS",
    "DEFAULT_COUNTRIES",
    "ChannelParams",
    "CountryParams",
    "GeoHoldout",
    "SimulationConfig",
    "SimulationResult",
    "geometric_adstock",
    "hill",
    "simulate",
    "true_response_curve",
]

__version__ = "0.1.0"
