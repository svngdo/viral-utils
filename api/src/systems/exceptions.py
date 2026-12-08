from src.core.exceptions import ConflictError, NotFoundError


class SystemNameExistsError(ConflictError):
    code = "SYSTEM_NAME_EXISTS"

    def __init__(self):
        super().__init__("A system with this name already exists")


class SystemNotFoundError(NotFoundError):
    code = "SYSTEM_NOT_FOUND"

    def __init__(self):
        super().__init__("System not found")


class NoSystemsFoundError(NotFoundError):
    code = "NO_SYSTEMS_FOUND"

    def __init__(self):
        super().__init__("No systems found")
