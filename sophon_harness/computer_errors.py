"""Errors raised by literal desktop control."""


class ComputerError(RuntimeError):
    def __init__(self, message, *, cause="invalid_action"):
        super().__init__(message)
        self.cause = cause
