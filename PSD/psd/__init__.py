"""
PSD: Personalised Speculative Decoding.

This package implements the dual-gated relaxed speculative decoding
algorithm described in the paper, together with the CoPE contrastive
decoding baseline and the OPPU plain-decoding baseline.

Public entry points:
    - ``psd.classifier.MLPClassifier``
    - ``psd.generator.RelaxedSpeculativeGenerator``
    - ``psd.decoders.standard_generate``
    - ``psd.decoders.cope_generate``
    - ``psd.cli.build_arg_parser`` / ``psd.cli.resolve_deprecated_aliases``
"""

# Lazy re-exports.  Heavy optional dependencies (``torch``,
# ``transformers``, ``peft``, ``rank_bm25``) are only imported when the
# corresponding submodule is first accessed, so lightweight tooling
# (e.g. the CLI parser, dataclass helpers) can be used in environments
# without the full ML stack installed.
from .cli import TASK_CHOICES, build_arg_parser, resolve_deprecated_aliases  # noqa: F401

__all__ = [
    "MLPClassifier",
    "RelaxedSpeculativeGenerator",
    "standard_generate",
    "cope_generate",
    "EXTRACTORS",
    "build_prompt",
    "build_arg_parser",
    "resolve_deprecated_aliases",
    "TASK_CHOICES",
]


def __getattr__(name):  # PEP 562 lazy attribute hook
    if name == "MLPClassifier":
        from .classifier import MLPClassifier
        return MLPClassifier
    if name == "RelaxedSpeculativeGenerator":
        from .generator import RelaxedSpeculativeGenerator
        return RelaxedSpeculativeGenerator
    if name in {"standard_generate", "cope_generate"}:
        from . import decoders
        return getattr(decoders, name)
    if name in {"EXTRACTORS", "build_prompt"}:
        from . import prompting
        return getattr(prompting, name)
    raise AttributeError(f"module 'psd' has no attribute {name!r}")

__version__ = "0.1.0"
