from src.exceptions import ConflictError


class SystemNameExistsError(ConflictError):
    def __init__(self):
        self.message = "A system with this name already exists"


class SystemNotFoundError(ConflictError):
    def __init__(self):
        self.message = "System not found"


class NoSystemsFoundError(ConflictError):
    def __init__(self):
        self.message = "No systems found"
