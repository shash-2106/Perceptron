"""Environment registry. Register a new ScenarioAdapter here to add a fourth environment."""
from __future__ import annotations

from src.physical_state.core.config import PerceptronConfig
from src.physical_state.core.exceptions import ConfigurationError
from src.physical_state.simulation.base import ScenarioAdapter
from src.physical_state.simulation.outdoor import OutdoorSimulator
from src.physical_state.simulation.rotating import RotatingSimulator
from src.physical_state.simulation.surface import SurfaceSimulator

SIMULATOR_CLASSES: dict[str, type[ScenarioAdapter]] = {
    cls.environment: cls for cls in (SurfaceSimulator, RotatingSimulator, OutdoorSimulator)
}


def create_simulator(config: PerceptronConfig, environment: str) -> ScenarioAdapter:
    env_config = config.environment(environment)
    try:
        cls = SIMULATOR_CLASSES[environment]
    except KeyError:
        raise ConfigurationError(f"No simulator implementation registered for {environment!r}") from None
    return cls(env_config, config.settings)


def create_simulators(config: PerceptronConfig, environments: list[str] | None = None) -> dict[str, ScenarioAdapter]:
    return {name: create_simulator(config, name) for name in (environments or config.enabled_environments)}
