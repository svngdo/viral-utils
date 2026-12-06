from src.core.exceptions import ConflictError, NotFoundError


class SystemNameExistsError(ConflictError):
    def __init__(self):
        self.message = "A system with this name already exists"


class SystemNotFoundError(NotFoundError):
    def __init__(self):
        self.message = "System not found"


class NoSystemsFoundError(NotFoundError):
    def __init__(self):
        self.message = "No systems found"
