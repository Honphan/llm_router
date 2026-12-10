"""Role selection: combine the math gate and the easy/hard router into one decision per prompt."""

from llmrouter.routing.roles import Decision, RoleConfig, RoleRouter, RoleSlot, active_components

__all__ = ["Decision", "RoleConfig", "RoleRouter", "RoleSlot", "active_components"]
