"""Offline checks for the generated Glimmer text index and its input validation."""

from hashlib import sha256
from io import BytesIO
from math import prod
import re
import unittest

import layout


def encode_header(raw):
    raw += b" " * (-len(raw) % 8)
    return len(raw).to_bytes(8, "little") + raw


class LayoutTests(unittest.TestCase):
    def test_generated_index(self):
        data = (layout.HERE / "layout.inc").read_bytes()
        self.assertEqual(sha256(data).hexdigest(),
                         "e2b345207939cbad4b6f83ed5b822ed3b20cd6b8b5c93484b773ae01cdca7d56")
        expected = layout.expected_tensors()
        self.assertEqual(len(expected), 418 * 3 + 209)
        records = {}
        spans = {1: [], 2: [], 3: []}
        for line in data.decode("ascii").splitlines():
            m = re.fullmatch(r'\{"([.\w]+)", ([123]), (\d+)ULL, (\d+), (\d+), (\d+)\},', line)
            self.assertIsNotNone(m)
            name = m[1]
            shard, start, size, n, k = map(int, m.groups()[1:])
            dtype, shape = expected[name]
            self.assertEqual(size, prod(shape) * (1 if dtype == "U8" else 2))
            self.assertEqual([n, k], shape if len(shape) == 2 else shape + [1])
            self.assertNotIn(name, records)
            records[name] = (shard, start)
            spans[shard].append((start, start + size))
        self.assertEqual(list(records), sorted(expected))
        for shard, begin, end in ((1, 59488, 5365367904), (2, 79296, 5325425088),
                                  (3, 54888, 3674087016)):
            for lo, hi in sorted(spans[shard]):
                self.assertEqual(lo, begin)
                begin = hi
            self.assertEqual(begin, end)

        prefix = "model.language_model.layers."
        self.assertEqual(records[prefix + "0.mlp.down_proj.weight_packed"], (1, 1508508768))
        for module, shards in (("22.self_attn.q_proj", {1, 2}), ("42.mlp.gate_proj", {2, 3})):
            self.assertEqual({records[prefix + module + ".weight_" + key][0]
                              for key in ("scale", "offset", "packed")}, shards)

    def test_bad_json_headers(self):
        for prefix in (b"", (1000).to_bytes(8, "little"), encode_header(b"{}"),
                       encode_header(b'{"__metadata__":{"format":"pt"},"a":1,"a":2}'),
                       encode_header(b'{"__metadata__":{"format":"pt","format":"pt"}}')):
            with self.subTest(prefix=prefix), self.assertRaises(ValueError):
                layout.decode_header(prefix)

    def test_distinguish_prefix_from_full_hash(self):
        block = encode_header(b'{"__metadata__":{"format":"pt"}}')
        prefix = block.ljust(layout.HEAD_SIZE, b"\0")
        full = prefix + b"abcd"
        head_hash = sha256(prefix).hexdigest()
        full_hash = sha256(full).hexdigest()
        self.assertEqual(layout.read_shard(BytesIO(full), head_hash, full_hash), (len(block), {}))
        with self.assertRaisesRegex(ValueError, "prefix"):
            layout.read_shard(BytesIO(prefix[:-1] + b"x"), head_hash, None)
        with self.assertRaisesRegex(ValueError, "full shard"):
            layout.read_shard(BytesIO(full[:-1] + b"x"), head_hash, full_hash)

    def test_reject_invalid_shard(self):
        expected = {"a": ("U8", [2, 1]), "b": ("BF16", [2])}
        a = {"dtype": "U8", "shape": [2, 1], "data_offsets": [0, 2]}
        b = {"dtype": "BF16", "shape": [2], "data_offsets": [2, 6]}
        rows = {}
        layout.add_shard(rows, expected, 1, 86, 80, {"b": b, "a": a})
        self.assertEqual(rows["b"], (1, 82, 4, 2, 1))
        with self.assertRaisesRegex(ValueError, "duplicate"):
            layout.add_shard(rows, expected, 2, 86, 80, {"a": a})
        for change in ({"shape": [1, 2]}, {"shape": [2, True]}, {"dtype": "F16"},
                       {"data_offsets": [-1, 1]}, {"data_offsets": [0, 1]},
                       {"data_offsets": [False, 2]}, {"data_offsets": [0, 2, 3]}, {"extra": 0}):
            with self.subTest(change=change), self.assertRaises(ValueError):
                layout.add_shard({}, expected, 1, 86, 80, {"a": {**a, **change}, "b": b})
        for header in ({"c": a, "b": b}, {"a": a}, {"b": b},
                       {"a": a, "b": {**b, "data_offsets": [1, 5]}},
                       {"a": a, "b": {**b, "data_offsets": [3, 7]}}):
            with self.subTest(header=header), self.assertRaises(ValueError):
                layout.add_shard({}, expected, 1, 86, 80, header)


if __name__ == "__main__":
    unittest.main()
