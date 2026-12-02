import unittest
from unittest import mock

import numpy as np

from prism.embed import BGEM3Embedder


class LazyModelLoadTests(unittest.TestCase):
    def test_constructor_does_not_load_model(self):
        with mock.patch("FlagEmbedding.FlagAutoModel") as fake_module:
            emb = BGEM3Embedder()
            self.assertIsNone(emb.model)
            fake_module.from_finetuned.assert_not_called()

    def test_encode_triggers_first_load(self):
        fake_model = mock.MagicMock()
        fake_model.encode.return_value = {
            "dense_vecs": np.zeros((1, 4), dtype=np.float32),
            "lexical_weights": [{"tok": 0.5}],
        }
        with mock.patch("FlagEmbedding.FlagAutoModel") as fake_module:
            fake_module.from_finetuned.return_value = fake_model
            emb = BGEM3Embedder(model_name="my-model", use_fp16=False, devices="cpu")
            emb.encode(["hello"])
            fake_module.from_finetuned.assert_called_once_with(
                "my-model", use_fp16=False, devices="cpu"
            )
            self.assertIs(emb.model, fake_model)

    def test_subsequent_encode_does_not_reload(self):
        fake_model = mock.MagicMock()
        fake_model.encode.return_value = {
            "dense_vecs": np.zeros((1, 4), dtype=np.float32),
            "lexical_weights": [{"tok": 0.5}],
        }
        with mock.patch("FlagEmbedding.FlagAutoModel") as fake_module:
            fake_module.from_finetuned.return_value = fake_model
            emb = BGEM3Embedder()
            emb.encode(["hello"])
            emb.encode(["again"])
            self.assertEqual(fake_module.from_finetuned.call_count, 1)


if __name__ == "__main__":
    unittest.main()
