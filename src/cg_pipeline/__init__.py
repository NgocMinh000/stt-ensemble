"""Reference-free, file-based Vietnamese ASR integration."""

from .pipeline import PipelineError, transcribe

__all__ = ["PipelineError", "transcribe"]
__version__ = "1.0.0"
