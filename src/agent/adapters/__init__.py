"""Domain-specific adapters for the shared perception campaign graph."""
from src.agent.adapters.base import DomainAdapter, YoloDomainAdapter
from src.agent.adapters.driving import DrivingAdapter
from src.agent.adapters.pcb import PCBAdapter

__all__ = ["DomainAdapter", "YoloDomainAdapter", "DrivingAdapter", "PCBAdapter"]
