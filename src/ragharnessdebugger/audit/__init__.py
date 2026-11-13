"""The audit layer: provenance verification, harness component checks and typed findings.

It reads frozen run records offline, uses no reference labels and makes no model calls.
"""

from .checks import audit_case
from .frozen_run import FrozenRun
from .layer import audit_run, selftests
from .replay import replay_policy

__all__ = ["FrozenRun", "audit_case", "audit_run", "replay_policy", "selftests"]
