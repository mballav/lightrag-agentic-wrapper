"""Errors raised by the LightRAG adapter and LLM service."""


class LightRAGAdapterError(RuntimeError):
    """Raised when a call to embedded LightRAG or the standalone server fails.

    Attributes:
        status_code: HTTP status from the LightRAG server, or ``None`` when the
            failure did not come from an HTTP response.

    The exception text is the ``message`` passed to the constructor.
    """

    def __init__(self, message: str, *, status_code: int | None = None) -> None:
        """Store the failure message and optional HTTP status.

        Args:
            message: Human-readable description of the failure.
            status_code: HTTP status returned by the LightRAG server, if any.
        """
        super().__init__(message)
        self.status_code = status_code


class LLMServiceError(RuntimeError):
    """Raised when a call to an upstream LLM through LiteLLM fails.

    Attributes:
        status_code: Provider HTTP status, or ``None`` when the failure had none.
        operation: LiteLLM operation name that failed, such as ``acompletion``.
        retryable: Whether the service already treated the error as worth retrying.

    The exception text is the ``message`` passed to the constructor. Callers
    that need to retry themselves should check ``retryable`` rather than the
    exception type alone.
    """

    def __init__(
        self,
        message: str,
        *,
        status_code: int | None = None,
        operation: str | None = None,
        retryable: bool = False,
    ) -> None:
        """Store the failure message and the call metadata callers need.

        Args:
            message: Human-readable description of the failure.
            status_code: Provider HTTP status, if the SDK attached one.
            operation: Name of the LiteLLM operation that failed.
            retryable: ``True`` when the underlying error matches the retry policy.
        """
        super().__init__(message)
        self.status_code = status_code
        self.operation = operation
        self.retryable = retryable
