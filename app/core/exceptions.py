"""Domain and API exception hierarchy for GeneWeaver."""


class GeneWeaverError(Exception):
    """Base exception for all GeneWeaver domain and application errors."""

    def __init__(self, message: str, *, code: str = "geneweaver_error", status_code: int = 400) -> None:
        super().__init__(message)
        self.message = message
        self.code = code
        self.status_code = status_code


class ValidationError(GeneWeaverError, ValueError):
    """Raised when user-supplied sequence, PAM, parameter, or filename input is invalid."""

    def __init__(self, message: str, *, code: str = "validation_error") -> None:
        super().__init__(message, code=code, status_code=422)


class FastaParseError(ValidationError):
    """Raised when a FASTA file or payload cannot be parsed safely."""

    def __init__(self, message: str) -> None:
        super().__init__(message, code="fasta_parse_error")
        self.status_code = 400


class PayloadTooLargeError(GeneWeaverError):
    """Raised when an uploaded FASTA or requested synthetic genome exceeds configured limits."""

    def __init__(self, message: str) -> None:
        super().__init__(message, code="payload_too_large", status_code=413)


class ResourceNotFoundError(GeneWeaverError):
    """Raised when a genome, guide, or job ID does not exist."""

    def __init__(self, message: str) -> None:
        super().__init__(message, code="not_found", status_code=404)


class BackendUnavailableError(GeneWeaverError):
    """Raised when a requested search backend is unavailable or unknown."""

    def __init__(self, message: str) -> None:
        super().__init__(message, code="backend_unavailable", status_code=400)


class JobStateError(GeneWeaverError):
    """Raised when a job transition (such as cancelling a completed job) is invalid."""

    def __init__(self, message: str) -> None:
        super().__init__(message, code="invalid_job_state", status_code=409)


class JobCancelledError(GeneWeaverError):
    """Internal control-flow exception raised when a running search job is cancelled."""

    def __init__(self, job_id: str) -> None:
        super().__init__(f"Search job '{job_id}' was cancelled.", code="job_cancelled", status_code=409)
