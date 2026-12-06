from src.core.exceptions import ConflictError, NotFoundError


class SystemNameExistsError(ConflictError):
    def __init__(self):
        super().__init__("A system with this name already exists")


class SystemNotFoundError(NotFoundError):
    def __init__(self):
        super().__init__("System not found")


class NoSystemsFoundError(NotFoundError):
    def __init__(self):
        super().__init__("No systems found")
