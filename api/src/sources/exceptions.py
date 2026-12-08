from src.exceptions import ConflictError


class SourceExternalIdExistsError(ConflictError):
    def __init__(self):
        self.message = "A source with this external id already exists"


class SourceNotFoundError(ConflictError):
    def __init__(self):
        self.message = "Source not found"


class NoSourcesFoundError(ConflictError):
    def __init__(self):
        self.message = "No source found"
