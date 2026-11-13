"""A changed controller must not silently violate its declared acceptance rule."""

import copy
import tempfile
import unittest
from pathlib import Path

from ragharnessdebugger.audit import FrozenRun
from ragharnessdebugger.audit.checks import audit_case, audit_terminal_acceptance
from ragharnessdebugger.audit.replay import replay_policy
from ragharnessdebugger.audit.rules import digest
from ragharnessdebugger.demo import create_fixture


class AcceptanceTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        root = Path(self.tmp.name)
        self.run = FrozenRun(create_fixture(root), project_root=root)
        self.state = copy.deepcopy(
            next(s for s in self.run.states if s["case_id"] == "demo:blocked")
        )

    def select_blocked(self):
        s = self.state
        r = next(r for r in s["records_main"] if r["name"] == "PLAIN_E0")
        s["final"].update(
            {k: r[k] for k in ("name", "answer", "citations", "candidate_id", "package")}
        )
        s["final"].update(decision="select", path="adjudicated")
        s["events"][-1]["payload"] = copy.deepcopy(s["final"])
        s["events"][-1]["event_hash"] = digest(
            {k: v for k, v in s["events"][-1].items() if k != "event_hash"}
        )
        s["event_head"] = s["events"][-1]["event_hash"]

    def test_changed_controller_is_flagged_even_with_valid_event_chain(self):
        self.assertFalse(any(f["type"] == "violation" for f in audit_case(self.run, self.state)))
        self.select_blocked()
        findings = audit_case(self.run, self.state)
        violations = [f for f in findings if f["type"] == "violation"]
        self.assertEqual([f["code"] for f in violations], ["terminal_acceptance_violation"])
        self.assertEqual(
            set(violations[0]["records"]["reasons"]),
            {"final_label_unreachable", "selected_candidate_vetoed"},
        )
        replay = replay_policy(self.run, self.state, "terminal_veto_off", findings)
        self.assertEqual(replay["status"], "invalid_trace")

    def terminal_findings(self):
        findings = []
        audit_terminal_acceptance(self.run, self.state, lambda *args: findings.append(args))
        return findings

    def test_candidate_specific_veto_still_applies_when_same_label_is_reachable(self):
        self.select_blocked()
        self.state["records_main"].append(
            {
                "name": "independent",
                "answer": self.state["final"]["answer"],
                "valid": True,
                "objection": False,
            }
        )
        findings = self.terminal_findings()
        self.assertEqual(findings[0][4]["reasons"], ["selected_candidate_vetoed"])

    def test_first_and_early_selection_allow_valid_candidates_and_followup_uses_veto(self):
        self.select_blocked()
        self.state["version"] = "0.2.0-reviewed"
        self.assertEqual(self.terminal_findings(), [])
        self.state["version"] = "0.4.1-reviewed"
        self.state["records_loop"] = copy.deepcopy(self.state["records_main"])
        self.assertEqual(self.terminal_findings()[0][2], "loop")
        self.state.pop("records_loop")
        self.state["records_pregate"] = self.state.pop("records_main")
        self.assertEqual(self.terminal_findings(), [])
