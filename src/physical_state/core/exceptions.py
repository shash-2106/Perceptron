"""Exception hierarchy. Callers can catch ``PerceptronError`` for any domain failure."""


class PerceptronError(Exception):
    """Base class for all errors raised by the physical-state system."""


class ConfigurationError(PerceptronError):
    """A configuration file is missing, malformed or internally inconsistent."""


class SimulationError(PerceptronError):
    """The simulator could not render a requested scenario."""


class ReproducibilityError(PerceptronError):
    """The same identifier produced different content (non-deterministic generation)."""


class StorageError(PerceptronError):
    """A database operation violated the storage contract."""


class LeakageError(PerceptronError):
    """Training, validation and test data overlap."""
