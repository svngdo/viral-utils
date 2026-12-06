from src.core.exceptions import ConflictError, NotFoundError


class SourceExternalIdExistsError(ConflictError):
    def __init__(self):
        super().__init__("A source with this platform and external ID already exists")


class SourceNotFoundError(NotFoundError):
    def __init__(self):
        super().__init__("Source not found")


class NoSourcesFoundError(NotFoundError):
    def __init__(self):
        super().__init__("No sources found")
