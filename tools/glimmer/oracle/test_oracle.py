"""Run with python3 -B -m unittest in this directory. No model files needed."""
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from oracle import Archive, a8, attention, bf16, embedding, kv4, rotate, unpack


class GlimmerTests(unittest.TestCase):
    def test_bf16_ties(self):
        x = np.array([0x3f808000, 0x3f818000, 0xbf808000, 0xbf818000], np.uint32)
        np.testing.assert_array_equal(bf16(x.view(np.float32)).view(np.uint32),
                                      [0x3f800000, 0x3f820000, 0xbf800000, 0xbf820000])

    def test_a8_scale_per_token_and_ties(self):
        rows = np.array([[127, -127, .5, -1.5, 2.5], [63.5, -63.5, .5, -1.5, 2.5],
                         [0, 0, 0, 0, 0]], np.float32)
        np.testing.assert_array_equal(a8(rows), [[127, -127, 0, -2, 2],
                                                [63.5, -63.5, .5, -1.5, 2.5],
                                                [0, 0, 0, 0, 0]])

    def test_kv_separate_groups_fractional_offsets(self):
        x = np.zeros((1, 1, 128), np.float32)
        x[..., :32] = [-1.5, 13.5, 0, 1] * 8
        x[..., 32:64] = -15
        x[..., 64:96] = 30
        y = kv4(x)
        np.testing.assert_array_equal(y[0, 0, :32], [-1.5, 13.5, .5, .5] * 8)
        np.testing.assert_array_equal(y[..., 32:], x[..., 32:])

    def test_embedding_is_normalized_before_layer_zero(self):
        class Table:
            def matrix(self, name, n, k):
                return (np.full((2, k // 2), 0x11, np.uint8),
                        np.array([[2] * (k // 256), [0.03125] * (k // 256)], np.float16),
                        np.zeros((2, k // 256), np.float16))

        raw, x = embedding(Table(), np.array([1, 0]))
        np.testing.assert_array_equal(raw[:, 0], [.03125, 2])
        expected = [v / np.sqrt(v * v + 1e-5) for v in [.03125, 2]]
        np.testing.assert_allclose(x[:, 0], expected, rtol=1e-6)

    def test_final_norm_is_uncentered(self):
        class Norms:
            def tensor(self, key, dtype, shape):
                return np.zeros(shape, np.uint16)

        x = np.ones((1, 6656), np.float32)
        final = Archive.norm(Norms(), "norm", x, 1e-5, centered=False)
        pre = Archive.norm(Norms(), "input_layernorm", x, 1e-5)
        np.testing.assert_array_equal(final, 0)
        np.testing.assert_allclose(pre, 1 / np.sqrt(1 + 1e-5), rtol=1e-6)

    def test_attention_score_scale(self):
        q = np.array([[[1, 1]], [[1, 1]]], np.float32)
        k = np.array([[[0, 0]], [[1, 1]]], np.float32)
        v = np.array([[[1, 0]], [[0, 1]]], np.float32)
        weight = 1 / (1 + np.exp(-np.sqrt(2)))
        np.testing.assert_allclose(attention(q, k, v, False)[1], [1 - weight, weight], rtol=1e-6)

    def test_half_split_rotation(self):
        x = np.array([[[1, 0, 0, 1]], [[1, 0, 0, 1]]], np.float32)
        y = rotate(x)
        np.testing.assert_array_equal(y[0], x[0])
        phi = 500000 ** -.5
        np.testing.assert_allclose(y[1, 0], [np.cos(1), -np.sin(phi), np.sin(1), np.cos(phi)],
                                   rtol=1e-6)

    def test_causal_groups_and_window(self):
        q = np.zeros((2049, 4, 1), np.float32)
        k = np.zeros((2049, 2, 1), np.float32)
        v = np.zeros_like(k)
        v[0, :, 0] = [1, -2]
        local = attention(q, k, v, True)
        full = attention(q, k, v, False)
        first = np.array([1, 1, -2, -2], np.float32)
        np.testing.assert_array_equal(local[0], first)
        np.testing.assert_array_equal(local[2047], first / 2048)
        np.testing.assert_array_equal(local[2048], 0)
        np.testing.assert_array_equal(full[2048], first / 2049)

    def test_split_matrix(self):
        # Split scale and offset across files as in the model index at layers 22 and 42.
        with tempfile.TemporaryDirectory(dir=Path(__file__).parent) as tmp:
            root = Path(tmp)
            names = {}
            for suffix, kind, data in [
                ("packed", "U8", np.full((2, 128), 0x31, np.uint8)),
                ("offset", "F16", np.array([[-2.5], [-1]], "<f2")),
                ("scale", "F16", np.array([[1], [.25]], "<f2")),
            ]:
                key = "m.weight_" + suffix
                names[key] = suffix + ".safetensors"
                header = json.dumps({key: dict(dtype=kind, shape=data.shape,
                                                data_offsets=[0, data.nbytes])}).encode()
                (root / names[key]).write_bytes(len(header).to_bytes(8, "little") + header + data.tobytes())
            (root / "model.safetensors.index.json").write_text(json.dumps({"weight_map": names}))
            weights = Archive(root, 1)
            rows = unpack(*weights.matrix("m", 2, 256))
            np.testing.assert_array_equal(rows, [[-1.5, .5] * 128, [0, .5] * 128])
            np.testing.assert_array_equal(weights.linear("m", np.ones((1, 256), np.float32), 2),
                                          [[-128, 64]])
            with self.assertRaises(ValueError):
                weights.matrix("m", 3, 256)


if __name__ == "__main__":
    unittest.main()
