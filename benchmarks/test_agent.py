import json
import unittest

from agent import score


class AgentScore(unittest.TestCase):
    def test_evidence_must_come_from_this_task_and_session(self):
        quote = "印刷費を抑えるため珊瑚を採用した。"
        reply = {"1": ["珊瑚", "s17", quote]}
        hit = {"session_id": "s17", "excerpt": quote}
        output = json.dumps({"data": {"results": [hit]}}, ensure_ascii=False)
        event = dict(task="1", args=["search", "キリカ"], code=0, stdout=output, stderr="", ns=1000000)
        error = dict(event, args=["show", "missing"], code=64, stdout="", stderr="missing")
        result = score([error, event], reply)
        self.assertEqual((result["correct"], result["supported"]), (1, 1))
        self.assertEqual((result["search"], result["show"], result["errors"]), (1, 1, 1))
        self.assertEqual(result["bytes"], len(output.encode()) + 7)
        self.assertEqual(result["chars"], len(output) + 7)
        self.assertEqual(result["ms"], 2)
        marked = quote.replace("珊瑚", "**珊瑚**")
        highlighted = dict(event, stdout=output.replace(quote, marked))
        for citation in (quote, marked):
            self.assertEqual(score([highlighted], {"1": ["珊瑚", "s17", citation]})["supported"], 1)
        truncated = dict(event, stdout=output.replace(quote, marked[:-2] + "..."))
        self.assertEqual(score([truncated], reply)["supported"], 0)
        for events in ([], [error], [dict(event, stdout="Usage: recall search")], [dict(event, task="2")],
                       [dict(event, stdout=output.replace("s17", "s18"))]):
            self.assertEqual(score(events, reply)["supported"], 0)
        for answer in (["藍色", "s17", quote], ["珊瑚", "s17", "採用"], ["珊瑚", "s18", quote]):
            self.assertEqual(score([event], {"1": answer})["supported"], 0)

    def test_empty_or_invalid_submissions_fail(self):
        for answers in ({}, [], {"0": []}, {"1": "abc"}):
            with self.assertRaises(SystemExit):
                score([], answers)


if __name__ == "__main__":
    unittest.main()
