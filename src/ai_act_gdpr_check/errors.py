"""Errors that mean "fix your setup", shown as one clear line. Anything else is a bug and keeps its traceback."""


class SetupError(Exception):
    pass


class ConfigError(SetupError, ValueError):
    """A setting or argument has a value the tool does not accept."""


class MissingDataError(SetupError, FileNotFoundError):
    """A step that should have run first (parse, index) has not."""


class CollectionMissing(SetupError, LookupError):
    """The Qdrant collection for this embedding model does not exist yet."""
