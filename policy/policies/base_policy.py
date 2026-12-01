#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Abstract interface for inference policies."""

from abc import ABC, abstractmethod

from utils.message import Observation, Action, WireConfig


class BasePolicy(ABC):
    """Base class for inference policies.

    Subclasses initialize their models, reset session state, accept observations
    through update_obs, and return predictions through get_action.
    """

    @abstractmethod
    def __init__(self, **kwargs):
        """Initialize the policy with implementation-specific keyword arguments."""
        pass

    @abstractmethod
    def reset(self):
        """Clear cached policy state when a task starts or the environment resets."""
        pass

    @abstractmethod
    def update_obs(self, observation: Observation):
        """Accept an observation containing images, state, and instruction data."""
        pass

    @abstractmethod
    def get_action(self) -> Action:
        """Return an Action containing the predicted action array and associated metadata."""
        pass

    def get_wire_config(self) -> WireConfig:
        """Describe how the slave should prepare observations."""
        return WireConfig()

    def set_instruction(self, instruction: str) -> None:
        """Apply the instruction received at the start of the session."""
        return None

    def set_session_id(self, session_id: str) -> None:
        """Bind subsequent inference to one runtime session."""
        return None

    def close(self) -> None:
        """Release policy-owned clients and other runtime resources."""
        return None
