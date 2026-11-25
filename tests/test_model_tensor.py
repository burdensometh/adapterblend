from __future__ import annotations

import unittest

from adapterblend.model.graph import BaseModel, LinearLayer
from adapterblend.model.tensor import add, identity, matmul, matvec, transpose
from adapterblend.runtime.errors import ShapeMismatch, ValidationError


class ModelTensorTests(unittest.TestCase):
    def test_identity_and_matmul(self) -> None:
        matrix = ((1.0, 2.0), (3.0, 4.0))
        self.assertEqual(matmul(identity(2), matrix), matrix)
        self.assertEqual(matvec(matrix, (2.0, -1.0)), (0.0, 2.0))

    def test_transpose(self) -> None:
        self.assertEqual(transpose(((1.0, 2.0, 3.0),)), ((1.0,), (2.0,), (3.0,)))

    def test_shape_failures_are_explicit(self) -> None:
        with self.assertRaises(ShapeMismatch):
            add(((1.0,),), ((1.0, 2.0),))
        with self.assertRaises(ShapeMismatch):
            matvec(((1.0, 2.0),), (1.0,))

    def test_model_checks_adjacent_layers(self) -> None:
        first = LinearLayer.create("first", [[1.0, 2.0]])
        second = LinearLayer.create("second", [[1.0, 2.0]])
        with self.assertRaises(ShapeMismatch):
            BaseModel.create([first, second])

    def test_model_requires_unique_names(self) -> None:
        layer = LinearLayer.create("same", [[1.0]])
        with self.assertRaises(ValidationError):
            BaseModel.create([layer, layer])


if __name__ == "__main__":
    unittest.main()
