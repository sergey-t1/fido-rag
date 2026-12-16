import json
import unittest
from unittest.mock import Mock

import judge


def make_results():
    return [
        {
            "chunk": {
                "text": "HOST defines NET host; ZONE defines ZONE host.",
                "metadata": {"source": "book.pdf", "page": 69},
            }
        }
    ]


def make_case(**overrides):
    case = {
        "id": "q03",
        "question": "What do the ZONE and HOST keys define?",
        "expected_facts": ["ZONE defines a zone host.", "HOST defines a net host."],
        "must_not_claim": ["HOST defines a zone host."],
        "answerable": True,
    }
    case.update(overrides)
    return case


class FakeResponse:
    def __init__(self, content):
        self.content = content

    def raise_for_status(self):
        pass

    def json(self):
        return {"message": {"content": self.content}}


class FakePost:
    """Returns queued judge replies in order and records each request."""

    def __init__(self, *replies):
        self.replies = list(replies)
        self.calls = []

    def __call__(self, url, json, timeout):
        self.calls.append(json)
        reply = self.replies.pop(0)
        return FakeResponse(reply if isinstance(reply, str) else _dumps(reply))


def _dumps(value):
    return json.dumps(value)


FACTS_REPLY = {
    "facts": [
        {"id": 1, "reason": "Stated.", "verdict": "present"},
        {"id": 2, "reason": "Says HOST is a zone host.", "verdict": "contradicted"},
    ],
    "forbidden": [{"id": 1, "asserted": True}],
}
CLAIMS_REPLY = {
    "claims": [
        {"claim": "ZONE defines a zone host.", "supported": "yes"},
        {"claim": "HOST defines a zone host.", "supported": "no"},
    ]
}


class JudgeRequestTests(unittest.TestCase):
    def test_requests_are_deterministic_and_schema_constrained(self):
        post = FakePost(FACTS_REPLY, CLAIMS_REPLY)
        judge.judge_case(make_case(), "Answer [1].", make_results(), abstained=False, post=post)

        fact_request, claims_request = post.calls
        self.assertEqual(fact_request["format"], judge.fact_schema(2, 1))
        self.assertEqual(claims_request["format"], judge.FAITHFULNESS_SCHEMA)
        for request in post.calls:
            self.assertEqual(request["options"]["temperature"], 0)
            self.assertFalse(request["stream"])

    def test_think_field_is_sent_only_when_set(self):
        post = FakePost(FACTS_REPLY, CLAIMS_REPLY, FACTS_REPLY, CLAIMS_REPLY)
        judge.judge_case(make_case(), "A.", make_results(), abstained=False, post=post)
        judge.judge_case(make_case(), "A.", make_results(), abstained=False, post=post, think=False)

        self.assertNotIn("think", post.calls[0])
        self.assertIs(post.calls[2]["think"], False)
        self.assertIs(post.calls[3]["think"], False)

    def test_judge_reply_with_inline_thinking_is_still_parsed(self):
        reply = "<think>checking</think>" + _dumps(FACTS_REPLY)
        verdict = judge.judge_case(
            make_case(), "A.", make_results(), abstained=False, post=FakePost(reply, CLAIMS_REPLY)
        )

        self.assertEqual(verdict["errors"], [])
        self.assertEqual(verdict["fact_score"], 0.5)

    def test_fact_prompt_numbers_facts_and_forbidden_statements(self):
        post = FakePost(FACTS_REPLY, CLAIMS_REPLY)
        judge.judge_case(make_case(), "Answer.", make_results(), abstained=False, post=post)

        user_prompt = post.calls[0]["messages"][1]["content"]
        self.assertIn("1. ZONE defines a zone host.\n2. HOST defines a net host.", user_prompt)
        self.assertIn("Forbidden statements:\n1. HOST defines a zone host.", user_prompt)

    def test_faithfulness_prompt_contains_retrieved_excerpts(self):
        post = FakePost(FACTS_REPLY, CLAIMS_REPLY)
        judge.judge_case(make_case(), "Answer.", make_results(), abstained=False, post=post)

        self.assertIn("[1] Source: book.pdf\nPage: 69", post.calls[1]["messages"][1]["content"])


class FactSchemaTests(unittest.TestCase):
    def test_schema_fixes_item_counts_and_ids(self):
        schema = judge.fact_schema(3, 1)
        facts = schema["properties"]["facts"]
        forbidden = schema["properties"]["forbidden"]

        self.assertEqual((facts["minItems"], facts["maxItems"]), (3, 3))
        self.assertEqual(facts["items"]["properties"]["id"]["enum"], [1, 2, 3])
        self.assertEqual(facts["items"]["properties"]["verdict"]["enum"], list(judge.FACT_SCORES))
        self.assertEqual((forbidden["minItems"], forbidden["maxItems"]), (1, 1))

    def test_empty_list_allows_no_items(self):
        forbidden = judge.fact_schema(2, 0)["properties"]["forbidden"]

        self.assertEqual((forbidden["minItems"], forbidden["maxItems"]), (0, 0))
        self.assertNotIn("enum", forbidden["items"]["properties"]["id"])


class JudgeScoringTests(unittest.TestCase):
    def test_scores_facts_forbidden_claims_and_faithfulness(self):
        verdict = judge.judge_case(
            make_case(), "Answer.", make_results(), abstained=False,
            post=FakePost(FACTS_REPLY, CLAIMS_REPLY),
        )

        self.assertEqual(verdict["fact_score"], 0.5)
        self.assertEqual(verdict["forbidden_violations"], 1)
        self.assertEqual(verdict["faithfulness"], 0.5)
        self.assertEqual(verdict["facts"][1]["verdict"], "contradicted")
        self.assertEqual(verdict["errors"], [])

    def test_usage_counts_calls_and_completion_tokens(self):
        class CountedResponse(FakeResponse):
            def json(self):
                return {"message": {"content": self.content}, "eval_count": 100}

        post = Mock(side_effect=[CountedResponse(_dumps(FACTS_REPLY)), CountedResponse(_dumps(CLAIMS_REPLY))])
        verdict = judge.judge_case(make_case(), "Answer.", make_results(), abstained=False, post=post)

        self.assertEqual(verdict["usage"], {"calls": 2, "completion_tokens": 200})

    def test_partial_verdicts_count_half(self):
        reply = {
            "facts": [
                {"id": 1, "reason": "", "verdict": "partial"},
                {"id": 2, "reason": "", "verdict": "present"},
            ],
            "forbidden": [{"id": 1, "asserted": False}],
        }
        claims = {"claims": [{"claim": "c", "supported": "partial"}]}
        verdict = judge.judge_case(
            make_case(), "Answer.", make_results(), abstained=False, post=FakePost(reply, claims)
        )

        self.assertEqual(verdict["fact_score"], 0.75)
        self.assertEqual(verdict["faithfulness"], 0.5)

    def test_abstention_skips_faithfulness(self):
        post = FakePost(FACTS_REPLY)
        verdict = judge.judge_case(make_case(), "I do not know.", make_results(), abstained=True, post=post)

        self.assertEqual(len(post.calls), 1)
        self.assertIsNone(verdict["faithfulness"])

    def test_unanswerable_case_without_facts_or_forbidden_skips_fact_check(self):
        post = FakePost(CLAIMS_REPLY)
        verdict = judge.judge_case(
            make_case(expected_facts=[], must_not_claim=[], answerable=False),
            "Some answer.", make_results(), abstained=False, post=post,
        )

        self.assertEqual(len(post.calls), 1)
        self.assertIsNone(verdict["fact_score"])

    def test_answer_with_no_claims_has_no_faithfulness_score(self):
        verdict = judge.judge_case(
            make_case(), "Answer.", make_results(), abstained=False,
            post=FakePost(FACTS_REPLY, {"claims": []}),
        )

        self.assertIsNone(verdict["faithfulness"])


class JudgeErrorTests(unittest.TestCase):
    def test_wrong_fact_ids_are_recorded_as_error_and_run_continues(self):
        bad = {"facts": [{"id": 1, "reason": "", "verdict": "present"}], "forbidden": [{"id": 1, "asserted": False}]}
        verdict = judge.judge_case(
            make_case(), "Answer.", make_results(), abstained=False, post=FakePost(bad, CLAIMS_REPLY)
        )

        self.assertIsNone(verdict["fact_score"])
        self.assertIn("expected 1..2", verdict["errors"][0])
        self.assertEqual(verdict["faithfulness"], 0.5)

    def test_reply_cut_at_token_limit_is_recorded_as_error(self):
        class CutResponse(FakeResponse):
            def json(self):
                return {"message": {"content": '{"facts": ['}, "done_reason": "length"}

        post = Mock(side_effect=[CutResponse(""), FakeResponse(_dumps(CLAIMS_REPLY))])
        verdict = judge.judge_case(make_case(), "Answer.", make_results(), abstained=False, post=post)

        self.assertIn("cut at num_predict", verdict["errors"][0])
        self.assertEqual(verdict["faithfulness"], 0.5)

    def test_requests_cap_reply_length(self):
        post = FakePost(FACTS_REPLY, CLAIMS_REPLY)
        judge.judge_case(make_case(), "A.", make_results(), abstained=False, post=post)

        self.assertGreater(post.calls[0]["options"]["num_predict"], 0)

    def test_extra_forbidden_items_are_ignored_when_none_were_asked(self):
        reply = {
            "facts": [
                {"id": 1, "reason": "", "verdict": "present"},
                {"id": 2, "reason": "", "verdict": "present"},
            ],
            "forbidden": [{"id": 1, "asserted": False}],
        }
        verdict = judge.judge_case(
            make_case(must_not_claim=[]), "A.", make_results(), abstained=False,
            post=FakePost(reply, CLAIMS_REPLY),
        )

        self.assertEqual(verdict["errors"], [])
        self.assertEqual(verdict["forbidden"], [])
        self.assertEqual(verdict["fact_score"], 1.0)

    def test_invalid_json_is_recorded_as_error(self):
        verdict = judge.judge_case(
            make_case(), "Answer.", make_results(), abstained=False,
            post=FakePost("not json", CLAIMS_REPLY),
        )

        self.assertIn("invalid JSON", verdict["errors"][0])

    def test_invalid_claim_verdict_is_recorded_as_error(self):
        claims = {"claims": [{"claim": "c", "supported": "maybe"}]}
        verdict = judge.judge_case(
            make_case(), "Answer.", make_results(), abstained=False,
            post=FakePost(FACTS_REPLY, claims),
        )

        self.assertIsNone(verdict["faithfulness"])
        self.assertIn("faithfulness", verdict["errors"][0])


if __name__ == "__main__":
    unittest.main()
