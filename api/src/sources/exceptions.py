from src.core.exceptions import ConflictError, NotFoundError


class SourceExternalIdExistsError(ConflictError):
    def __init__(self):
        self.message = "A source with this external id already exists"


class SourceNotFoundError(NotFoundError):
    def __init__(self):
        self.message = "Source not found"


class NoSourcesFoundError(NotFoundError):
    def __init__(self):
        self.message = "No sources found"
