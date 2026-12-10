"""Errors raised by literal desktop control."""


class ComputerError(RuntimeError):
    def __init__(self, message, *, cause="invalid_action", matches=None):
        super().__init__(message)
        self.cause = cause
        self.matches = matches
