"""Instance configuration for the two frozen reference controllers."""

from contextvars import ContextVar
from hashlib import sha256
from pathlib import Path

from .core import hash_json
from .evidence import EvidenceSettings
from .jev import JevSpec


def source_hashes():
    """Identify the installed implementation, independently of the historical notebooks."""
    return {
        p.name: sha256(p.read_bytes()).hexdigest()
        for p in sorted(Path(__file__).parent.glob("*.py"))
    }


class HarnessRuntime:
    """Configuration is local to one controller; no notebook session state is required."""

    def __init__(
        self,
        *,
        cfg=None,
        spec=None,
        edit_rule="prefer_over_keep",
        edit_threshold=0.15,
        max_edits=2,
        residual_options=30,
        jev_advisory=True,
        evidence_gate_override=None,
        event_files=False,
        source_run=None,
        parents=None,
    ):
        self.cfg = cfg or EvidenceSettings()
        self.spec = spec or JevSpec()
        self.edit_rule = edit_rule
        self.edit_threshold = edit_threshold
        self.max_edits = max_edits
        self.residual_options = residual_options
        self.jev_advisory = jev_advisory
        self.evidence_gate_override = evidence_gate_override
        self.event_files = event_files
        self.source_run = source_run
        self.parents = parents or {}
        self.call_context = ContextVar("harness_component", default={})
        self._implementation_hash = hash_json(source_hashes())

    def code_hash(self):
        return self._implementation_hash

    @classmethod
    def from_identity(cls, identity, *, parents=None):
        return cls(
            cfg=EvidenceSettings(**identity["cfg"]),
            spec=JevSpec(**identity["jev_spec"]),
            edit_rule=identity.get("edit_rule", "prefer_over_keep"),
            edit_threshold=identity.get("threshold", 0.15),
            max_edits=identity["max_edits"],
            residual_options=identity["residual_options"],
            jev_advisory=identity["jev_advisory"],
            source_run=identity.get("source_run"),
            parents=parents,
        )
