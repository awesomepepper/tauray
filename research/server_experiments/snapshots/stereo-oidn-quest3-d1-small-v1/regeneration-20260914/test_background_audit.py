"""Regression tests for background-aware raw validation; no rendering/writes."""
import unittest
import numpy as np
from regenerate import audit_image_values


class BackgroundAuditTests(unittest.TestCase):
    def setUp(self):
        self.values = np.ones((3, 2, 2), dtype=np.float32)
        self.depth = np.full((2, 2), .5, dtype=np.float32)
        self.keys = np.zeros((2, 2, 2), dtype=np.uint32)

    def audit(self):
        return audit_image_values('albedo', self.values, depth=self.depth, surface_keys=self.keys)

    def background(self):
        self.depth[0, 0] = 1
        self.keys[:, 0, 0] = 0xffffffff

    def test_finite_surface(self):
        self.assertEqual(self.audit(), 0)

    def test_nan_background_allowed_without_mutating_input(self):
        self.background()
        self.values[:, 0, 0] = np.nan
        self.assertEqual(self.audit(), 1)
        self.assertTrue(np.isnan(self.values[:, 0, 0]).all())
        self.assertTrue(np.isfinite(np.nan_to_num(self.values, nan=0)).all())

    def test_surface_nan_rejected(self):
        self.values[:, 0, 0] = np.nan
        with self.assertRaises(AssertionError): self.audit()

    def test_depth_without_invalid_keys_rejected(self):
        self.depth[0, 0] = 1
        self.values[:, 0, 0] = np.nan
        with self.assertRaises(AssertionError): self.audit()

    def test_invalid_keys_without_background_depth_rejected(self):
        self.keys[:, 0, 0] = 0xffffffff
        self.values[:, 0, 0] = np.nan
        with self.assertRaises(AssertionError): self.audit()

    def test_only_one_invalid_key_rejected(self):
        self.background()
        self.keys[1, 0, 0] = 0
        self.values[:, 0, 0] = np.nan
        with self.assertRaises(AssertionError): self.audit()

    def test_background_infinity_rejected(self):
        self.background()
        for value in (np.inf, -np.inf):
            self.values[:, 0, 0] = value
            with self.assertRaises(AssertionError): self.audit()

    def test_invalid_depth_rejected(self):
        self.depth[0, 0] = np.nan
        with self.assertRaises(AssertionError): self.audit()

    def test_other_fields_never_accept_nan(self):
        self.background()
        self.values[:, 0, 0] = np.nan
        for field in ('beauty', 'reference', 'shading_normal', 'flat_normal', 'material', 'confidence', 'depth'):
            with self.subTest(field=field), self.assertRaises(AssertionError):
                audit_image_values(field, self.values, depth=self.depth, surface_keys=self.keys)

    def test_negative_albedo_rejected_even_with_background_nan(self):
        self.background()
        self.values[:, 0, 0] = np.nan
        self.values[0, 1, 1] = -1
        with self.assertRaises(AssertionError): self.audit()

    def test_black_beauty_and_reference_rejected(self):
        for field in ('beauty', 'reference'):
            with self.assertRaises(AssertionError): audit_image_values(field, np.zeros_like(self.values))


if __name__ == '__main__':
    unittest.main(verbosity=2)
