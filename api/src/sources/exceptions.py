from src.core.exceptions import ConflictError, NotFoundError


class SourceExternalIdExistsError(ConflictError):
    code = "SOURCE_EXTERNAL_ID_EXISTS"

    def __init__(self):
        super().__init__("A source with this external id already exists")


class SourceNotFoundError(NotFoundError):
    code = "SOURCE_NOT_FOUND"

    def __init__(self):
        super().__init__("Source not found")


class NoSourcesFoundError(NotFoundError):
    code = "NO_SOURCES_FOUND"

    def __init__(self):
        super().__init__("No sources found")
