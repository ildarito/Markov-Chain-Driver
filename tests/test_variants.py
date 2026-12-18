"""Small synthetic checks for the optional matrix verifier. No downloads required."""
import hashlib
import io
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from verify_variants import check_csr, download, verify_file


class MatrixChecks(unittest.TestCase):
    def setUp(self):
        self.rows = dict(row_speed_bin=np.array([-1, 0, 0]),
                         row_current_state=np.array([2, 1, 2]),
                         row_start_1based=np.array([1, 2, 4, 5], dtype=np.uint64),
                         target_state=np.array([1, 1, 2, 2]),
                         probability=np.array([1., .75, .25, 1.]))

    def test_signed_bins_and_normalization(self):
        self.assertEqual(check_csr(self.rows, 2), 0)

    def test_invalid_rows(self):
        for field, values in [
            ("row_speed_bin", [1, 0, 0]),
            ("row_current_state", [2, 1, 1]),
            ("row_current_state", [2, 0, 2]),
            ("row_start_1based", [0, 2, 4, 5]),
            ("row_start_1based", [1, 4, 3, 5]),
            ("row_start_1based", [1, 2, 2, 5]),
            ("row_start_1based", [1, 2, 4, 6]),
            ("target_state", [1, 1, 2, 3]),
            ("target_state", [1, 1, 2]),
            ("probability", [1., np.nan, .25, 1.]),
            ("probability", [1., -.1, 1.1, 1.]),
            ("probability", [1., .75, .26, 1.]),
        ]:
            with self.subTest(field=field, values=values), self.assertRaises(ValueError):
                check_csr({**self.rows, field: np.array(values, dtype=self.rows[field].dtype)}, 2)

    def test_download_requires_correct_size_and_hash(self):
        payload = b"example"
        item = dict(url="https://example.org/sample.mat", bytes=len(payload),
                    sha256=hashlib.sha256(payload).hexdigest())
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "sample.mat"
            for bad in (b"<html/>", b"short", b"too many bytes"):
                with patch("verify_variants.urlopen", return_value=io.BytesIO(bad)):
                    with self.assertRaises(ValueError):
                        download(path, item)
                self.assertEqual(list(path.parent.iterdir()), [])
            with patch("verify_variants.urlopen", return_value=io.BytesIO(payload)):
                download(path, item)
            verify_file(path, item)
