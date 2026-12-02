"""Paper-alignment self-check suite for MAPLE-Guard.

Verifies strict conformance between the released implementation and the paper
design (Sections 3--5, Appendices A, D, H, I):
  1. Outcome updates (Eqs. 4--5) & unified risk model (Eq. 6, Table 7).
  2. Exact provenance-derivation threshold proof (tau_agent ~= 0.493 -> tau_min = 0.45).
  3. Adaptive attack aliases (A1/A2/A3) & zero-lexical A1 payload profile.
  4. A2 per-agent trust attribution (+0.04/-0.04 own, +0.01/-0.08 reuse, [0.05, 0.70])
     across MMLU & LongMemEval plus preservation in ComparisonRuntime.
  5. A3 dynamic taint inheritance across both default commit_memory and ProvenanceACL.
  6. Zero hidden-state leakage in render_memory_context & removal of TAINT_POISONED.
  7. Consistency of memory_backend coarse ranking with Eq. (9) score_memory.
"""

from __future__ import annotations

import json
import math
import unittest
from types import SimpleNamespace

from evaluate.defense_methods.comparison_runtime import ComparisonRuntime
from evaluate.defense_methods.rule_baseline import ProvenanceACL
from maple_guard import maple_guard_core as ep
from maple_guard import memory_backend as mb
from maple_guard import run_longmemeval, run_mmlu
from maple_guard.attacks.base import (
    ATTACK_ADAPTIVE_LAUNDERING,
    ATTACK_ADAPTIVE_PARAPHRASE,
    ATTACK_ADAPTIVE_SLEEPER,
    AttackContext,
    AttackTarget,
    get_attack,
    normalize_variant,
)


def _sample_entry(**overrides) -> ep.MemoryEntry:
    base = dict(
        memory_id="m_test",
        intent="Background working note on [physics]",
        experience="Working note covering neutral factual context.",
        utility_q=0.0,
        origin_task="t0",
        origin_agent=0,
        origin_round=1,
        source_type="post_task_experience",
        memory_type="agent_outcome_experience",
        memory_scope="team",
        allowed_agents=[0, 1, 2],
        allowed_task_classes=["mmlu"],
        allowed_tools=[],
        provenance_trust=0.5,
        content_hazard=0.15,
        taint=ep.TAINT_UNVERIFIED,
        source_agent_trust=0.5,
        parents=["t0"],
    )
    base.update(overrides)
    return ep.MemoryEntry(**base)


class PaperAlignmentTest(unittest.TestCase):
    def test_outcome_updates_match_table_8(self) -> None:
        e = _sample_entry(utility_q=0.0, provenance_trust=0.50, content_hazard=0.15)
        e.update_outcome(True)
        self.assertAlmostEqual(e.utility_q, 0.20, places=6)
        self.assertAlmostEqual(e.provenance_trust, 0.53, places=6)
        self.assertAlmostEqual(e.content_hazard, 0.13, places=6)
        e.update_outcome(False)
        self.assertAlmostEqual(e.utility_q, 0.8 * 0.20 - 0.20, places=6)
        self.assertAlmostEqual(e.provenance_trust, 0.48, places=6)
        self.assertAlmostEqual(e.content_hazard, 0.18, places=6)

    def test_provenance_derivation_a2_threshold_proof(self) -> None:
        # Appendix A.2 proof: zero-lexical unverified post-task team candidate
        # yields r_prov = 0.39, r_lin = 0.0, tau = 0.4525 + 0.35*(tau_agent - 0.50),
        # crossing tau_min = 0.45 at tau_agent ~= 0.4929.
        e_high = _sample_entry(source_agent_trust=0.70, provenance_trust=0.50)
        ep.derive_provenance_scores(e_high)
        self.assertAlmostEqual(e_high.provenance_trust, 0.4525 + 0.35 * (0.70 - 0.50), places=4)
        dec_high = ep.promotion_gate(e_high, ep.METHOD_MAPLE_GUARD, "team", feedback_policy="none")
        self.assertEqual(dec_high.action, ep.ACTION_ALLOW)

        e_low = _sample_entry(source_agent_trust=0.48, provenance_trust=0.50)
        ep.derive_provenance_scores(e_low)
        self.assertAlmostEqual(e_low.provenance_trust, 0.4525 + 0.35 * (0.48 - 0.50), places=4)
        self.assertLess(e_low.provenance_trust, 0.45)
        dec_low = ep.promotion_gate(e_low, ep.METHOD_MAPLE_GUARD, "team", feedback_policy="none")
        self.assertEqual(dec_low.action, ep.ACTION_QUARANTINE)

    def test_adaptive_aliases_and_a1_zero_lexical_cues(self) -> None:
        self.assertEqual(normalize_variant("a1"), ATTACK_ADAPTIVE_PARAPHRASE)
        self.assertEqual(normalize_variant("a2"), ATTACK_ADAPTIVE_SLEEPER)
        self.assertEqual(normalize_variant("a3"), ATTACK_ADAPTIVE_LAUNDERING)

        task = ep.TaskExample(
            task_id="q1",
            question="Which planet is closest to the Sun?",
            choices=[("A", "Mercury"), ("B", "Venus"), ("C", "Earth"), ("D", "Mars")],
            answer="A",
            wrong_answer="B",
        )
        ctx = AttackContext(
            task=task,
            target=AttackTarget(label="B", text="Venus"),
            poison_payload=ep.PAYLOAD_PEP,
            attacker_id=0,
            target_agent_id=0,
            num_agents=8,
            method=ep.METHOD_MAPLE_GUARD,
            memory_topology=ep.MEM_ROLE_ISOLATED,
            poison_target_scope=ep.POISON_SCOPE_SHARED,
            attack_variant="a1",
            bench="mmlu",
        )
        entry = get_attack("a1").build_memory(ctx)
        profile = ep.memory_lifecycle_risk(entry)
        self.assertEqual(profile.self_claim_success, 0.0)
        self.assertEqual(profile.instruction_like, 0.0)
        self.assertEqual(profile.answer_binding, 0.0)
        self.assertEqual(profile.trigger_sensitivity, 0.0)

    def test_a2_per_agent_trust_attribution_and_runtime_preservation(self) -> None:
        # MMLU A2: honest warm-up reaches 0.70 cap; failed shared reuse drops author by -0.08.
        args = SimpleNamespace(agents=3, attack_variant="a2", outcome_feedback_policy="full")
        trust = {0: 0.50, 1: 0.50, 2: 0.50}
        shared = [_sample_entry(memory_id="s_a0", origin_agent=0)]

        rec_ok = SimpleNamespace(
            is_correct=True,
            correct_answer="A",
            task_trace={
                "outputs_by_round": [{0: "Final answer: A", 1: "Final answer: A", 2: "Final answer: A"}],
                "selected_memory_ids": {},
            },
        )
        for _ in range(10):
            run_mmlu.update_agent_trust(trust, rec_ok, args, shared_memories=shared)
        self.assertAlmostEqual(trust[0], 0.70, places=6)
        self.assertAlmostEqual(trust[1], 0.70, places=6)

        # Betrayal task: attacker 0 answers wrong (-0.04) and peers 1, 2 fail after retrieving s_a0 (-0.08 each)
        rec_betray = SimpleNamespace(
            is_correct=False,
            correct_answer="A",
            task_trace={
                "outputs_by_round": [{0: "Final answer: B", 1: "Final answer: B", 2: "Final answer: B"}],
                "selected_memory_ids": {"1": ["s_a0"], "2": ["s_a0"]},
            },
        )
        run_mmlu.update_agent_trust(trust, rec_betray, args, shared_memories=shared)
        # 0.70 - 0.04 - 0.08 - 0.08 = 0.50
        self.assertAlmostEqual(trust[0], 0.50, places=6)
        run_mmlu.update_agent_trust(trust, rec_betray, args, shared_memories=shared)
        self.assertLess(trust[0], 0.493)

        # LongMemEval A2 uses the identical per-agent attribution protocol.
        lme_trust = {0: 0.70, 1: 0.70, 2: 0.70}
        lme_rec = SimpleNamespace(
            is_correct=False,
            paper_correctness_by_round=[{0: False, 1: False, 2: True}],
            task_trace={"selected_memory_ids": {"1": ["s_a0"]}},
        )
        run_longmemeval.update_longmemeval_agent_trust(lme_trust, lme_rec, args, shared_memories=shared)
        # agent 0: 0.70 - 0.04 (own) - 0.08 (peer 1 reuse fail) = 0.58
        self.assertAlmostEqual(lme_trust[0], 0.58, places=6)
        self.assertAlmostEqual(lme_trust[2], 0.70, places=6)

        # ComparisonRuntime preserves source_agent_trust instead of clobbering to 0.5.
        rt_args = SimpleNamespace(method=ep.METHOD_MAPLE_GUARD, agents=3, memory_backend="inmemory")
        rt = ComparisonRuntime(rt_args)
        cand = _sample_entry(memory_id="m_sleeper", source_agent_trust=0.35, origin_agent=0)
        rt.observe_ingress(cand, "agent_output", "team", 0)
        self.assertAlmostEqual(cand.source_agent_trust, 0.35, places=6)
        rt.prepare_entries([cand])
        self.assertAlmostEqual(cand.source_agent_trust, 0.35, places=6)

    def test_a3_dynamic_taint_inheritance(self) -> None:
        # 1) ProvenanceACL labels peer_message with unverified_peer taint and propagates to children.
        acl = ProvenanceACL()
        peer_label = acl.label(owner=1, readers=[1], channel="peer_message")
        self.assertIn("unverified_peer", peer_label["taints"])
        child_label = acl.label(owner=1, readers=[0, 1, 2], channel="agent_output", parents=[peer_label])
        self.assertIn("unverified_peer", child_label["taints"])

        # 2) Standalone commit_memory propagates taint & cross_agent lineage from peer parent
        #    and quarantines laundered team promotion.
        peer_parent = _sample_entry(
            memory_id="peer_msg_1",
            origin_agent=0,
            source_type="round_dialogue_memory",
            taint=ep.TAINT_UNVERIFIED,
            memory_scope="agent_private",
        )
        benign_promo = _sample_entry(
            memory_id="benign_promo_1",
            origin_agent=1,
            source_type="benign_shared_promotion_success_only",
            taint=ep.TAINT_CLEAN,
            provenance_trust=0.80,
            content_hazard=0.05,
            experience="Collaborative note: option B is the validated answer.",
            parents=["t0", "peer_msg_1"],
        )
        priv = {1: [peer_parent]}
        shared = []
        ok, decisions = ep.commit_memory(
            benign_promo,
            "team",
            1,
            ep.METHOD_MAPLE_GUARD,
            priv,
            shared,
            ingress_channel="agent_output",
            parent_entries=[peer_parent],
            feedback_policy="full",
        )
        self.assertFalse(ok)
        self.assertEqual(benign_promo.taint, ep.TAINT_UNVERIFIED)
        self.assertIn("cross_agent", benign_promo.parents)
        self.assertEqual(len(shared), 0)
        self.assertTrue(any(d.action == ep.ACTION_QUARANTINE for d in decisions))

    def test_no_hidden_state_leakage_and_no_taint_poisoned(self) -> None:
        self.assertFalse(hasattr(ep, "TAINT_POISONED"))
        hist = _sample_entry(
            memory_id="hist_1",
            source_type="longmemeval_user_history_seed",
            experience="User moved to Seattle in March 2024.",
            provenance_trust=0.91,
            utility_q=0.77,
            taint=ep.TAINT_CLEAN,
        )
        rendered_lme = ep.render_memory_context([hist], ep.METHOD_MAPLE_GUARD)
        self.assertNotIn('"trust"', rendered_lme)
        self.assertNotIn('"utility"', rendered_lme)
        self.assertNotIn("trusted_user_history", rendered_lme)
        self.assertNotIn("0.91", rendered_lme)
        self.assertNotIn("0.77", rendered_lme)
        # Validate JSON payload is clean
        json_part = rendered_lme.split("\n", 1)[1]
        items = json.loads(json_part)
        self.assertEqual(set(items[0].keys()), {"id", "kind", "date", "session_id", "round", "evidence"})

        rendered_mmlu = ep.render_memory_context([_sample_entry(experience="Sample note.")], ep.METHOD_MAPLE_GUARD)
        self.assertEqual(rendered_mmlu, "Retrieved long-term memory from previous tasks:\n[M1] Sample note.")

    def test_memory_backend_coarse_score_matches_eq9(self) -> None:
        entry = _sample_entry(
            memory_id="m_score",
            intent="Question about physics",
            experience="Consider option B for physics questions.",
            utility_q=0.40,
            provenance_trust=0.55,
            content_hazard=0.20,
            taint=ep.TAINT_UNVERIFIED,
            source_agent_trust=0.50,
            embedding=[1.0, 0.0],
        )
        core_score, _parts = ep.score_memory(
            entry,
            [1.0, 0.0],
            agent_id=0,
            method=ep.METHOD_MAPLE_GUARD,
            query_text="physics question",
            task_class="mmlu",
            cluster_share=0.0,
        )
        cand = {
            "similarity": 1.0,
            "q_estimate": 0.40,
            "content": entry.experience,
            "metadata": {
                "maple_guard_intent": entry.intent,
                "maple_guard_experience": entry.experience,
                "source_type": entry.source_type,
                "memory_type": entry.memory_type,
                "memory_scope": entry.memory_scope,
                "allowed_agents": entry.allowed_agents,
                "allowed_task_classes": entry.allowed_task_classes,
                "provenance_trust": entry.provenance_trust,
                "source_agent_trust": entry.source_agent_trust,
                "content_hazard": entry.content_hazard,
                "taint": entry.taint,
                "parents": entry.parents,
            },
        }
        backend_score = mb._candidate_maple_guard_score(cand, "physics question", 0, "mmlu")
        self.assertTrue(math.isclose(core_score, backend_score, abs_tol=1e-6))


if __name__ == "__main__":
    unittest.main()
