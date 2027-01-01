"""Offline negative controls for the Windows GPU gate."""
from io import BytesIO
import json
from pathlib import Path
import sys
import unittest
from unittest.mock import Mock

sys.path.insert(0, str(Path(__file__).resolve().parent))
import text_guard as guard
from repro_dflash_memory import verify_long_draft


class TextGate(unittest.TestCase):
    def setUp(self):
        self.rows = []
        for name, body in guard.workload([]):
            n = int(name) if name.isdigit() else 224000 if name.startswith("long-") else 4096
            prep = name == "prepare"
            self.rows.append(dict(name=name, digest="a"*64, prompt=n+150, tokens=0 if prep else 192,
                                  cached=0 if prep else n, tps=0 if prep else 100,
                                  local=14328524800, prefill=40, wall=2000))
            self.rows[-1]["nonlocal"] = 101683200

    def test_no_drift(self):
        guard.compare(self.rows, self.rows)

    def test_changed_or_missing_measurement(self):
        for index, field, value in [
            (1, "digest", "b"*64), (1, "tokens", 191), (1, "prompt", 4247),
            (1, "prefill", 200), (1, "cached", 0), (2, "cached", 4095),
            (2, "local", 14328524801), (2, "nonlocal", 107374182),
            (3, "tps", float("nan")), (4, "tps", 40), (-1, "wall", 4000),
            (-1, "name", "wrong"), (-3, "tps", 15), (0, "tokens", 1), (1, "wall", 4000),
        ]:
            with self.subTest(field=field, index=index), self.assertRaises(RuntimeError):
                candidate = [r.copy() for r in self.rows]
                candidate[index][field] = value
                guard.compare(self.rows, candidate)
        with self.assertRaises(RuntimeError):
            guard.compare(self.rows, self.rows[:-1])

    def test_small_sustained_slowdown(self):
        for group in ("warm-", "long-"):
            candidate = [dict(r, tps=94) if r["name"].startswith(group) else r for r in self.rows]
            with self.assertRaisesRegex(RuntimeError, "median"):
                guard.compare(self.rows, candidate)

    def test_actual_http_fields(self):
        client = Mock()
        name, body = next(guard.workload([]))
        usage = dict(prompt_tokens=4246, completion_tokens=0, muse_cached=0,
                     muse_prefill_ms=35, **{"response_token/s": 0})
        client.open.return_value = BytesIO(json.dumps(usage).encode())
        self.assertEqual(guard.measure(client, 1234, name, body)["tokens"], 0)
        self.assertTrue(client.open.call_args.args[0].full_url.endswith("/chat/prefill"))
        usage.update(completion_tokens=2, **{"response_token/s": 90})
        digests = set()
        for reason in ("first", "changed"):
            message = dict(content="class LRUCache: pass", reasoning_content=reason)
            data = dict(model=guard.ULTRA, usage=usage, choices=[dict(message=message, finish_reason="stop")])
            client.open.return_value = BytesIO(json.dumps(data).encode())
            digests.add(guard.measure(client, 1234, "warm-0", body)["digest"])
        self.assertEqual(len(digests), 2)
        self.assertTrue(client.open.call_args.args[0].full_url.endswith("/chat/completions"))
        message["content"] = "43"
        client.open.return_value = BytesIO(json.dumps(data).encode())
        with self.assertRaisesRegex(RuntimeError, "incorrect answer"):
            guard.measure(client, 1234, guard.ULTRA, body)
        client.open.return_value = BytesIO(json.dumps(data).encode())
        with self.assertRaisesRegex(RuntimeError, "no Python definition"):
            guard.measure(client, 1234, "warm-0", body)

    def test_vision_and_switching(self):
        log = (f"[MODEL] loaded {guard.ULTRA} (ctx=294912)\n"
               f"[MODEL] hot-swapped {guard.ULTRA} -> {guard.BASE} (ctx=294912)\n"
               f"[MODEL] hot-swapped {guard.BASE} -> {guard.ULTRA} (ctx=294912)\n").encode()
        guard.check_log(log)
        for bad in (log.splitlines()[0], log + b"[VISION] loaded x", log + b"Using one slot",
                    log + b"[MODEL] loaded again", log + b"shed DFlashDraft"):
            with self.assertRaises(RuntimeError):
                guard.check_log(bad)

    def test_neural_draft_not_suffix(self):
        log = (b"[HTTP] round=0 rec=self tok=25 prompt=226539 dflash_rounds=0 local_accepted=24\n"
               b"[HTTP] round=1 rec=user tok=103 prompt=226567 dflash_rounds=14 local_accepted=0\n")
        verify_long_draft(log)
        for bad in (b"", log.splitlines()[0], log + log.splitlines()[0], log + b"shed DFlashDraft"):
            with self.assertRaises(RuntimeError):
                verify_long_draft(bad)
        with self.assertRaises(RuntimeError):
            verify_long_draft(log, [71000, 226539])


if __name__ == "__main__":
    unittest.main()
