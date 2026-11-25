"""Small dense tensor primitives with strict shape and finite-value contracts."""

from __future__ import annotations

import math
from typing import Iterable, Sequence

from adapterblend.runtime.errors import ShapeMismatch, ValidationError

Vector = tuple[float, ...]
Matrix = tuple[Vector, ...]


def as_vector(values: Iterable[float], *, name: str = "vector") -> Vector:
    result = tuple(float(value) for value in values)
    if not result:
        raise ShapeMismatch(f"{name} must not be empty")
    ensure_finite_vector(result, name=name)
    return result


def as_matrix(rows: Iterable[Iterable[float]], *, name: str = "matrix") -> Matrix:
    matrix = tuple(tuple(float(value) for value in row) for row in rows)
    if not matrix or not matrix[0]:
        raise ShapeMismatch(f"{name} must contain at least one row and column")
    width = len(matrix[0])
    if any(len(row) != width for row in matrix):
        raise ShapeMismatch(f"{name} is ragged")
    ensure_finite_matrix(matrix, name=name)
    return matrix


def shape(matrix: Matrix) -> tuple[int, int]:
    return len(matrix), len(matrix[0])


def ensure_finite(value: float, *, name: str) -> None:
    if not math.isfinite(value):
        raise ValidationError(f"{name} must be finite, got {value!r}")


def ensure_finite_vector(vector: Sequence[float], *, name: str = "vector") -> None:
    for index, value in enumerate(vector):
        ensure_finite(float(value), name=f"{name}[{index}]")


def ensure_finite_matrix(matrix: Sequence[Sequence[float]], *, name: str = "matrix") -> None:
    for row_index, row in enumerate(matrix):
        for column_index, value in enumerate(row):
            ensure_finite(float(value), name=f"{name}[{row_index}][{column_index}]")


def zeros(rows: int, columns: int) -> Matrix:
    if rows <= 0 or columns <= 0:
        raise ShapeMismatch("matrix dimensions must be positive")
    return tuple(tuple(0.0 for _ in range(columns)) for _ in range(rows))


def identity(size: int) -> Matrix:
    if size <= 0:
        raise ShapeMismatch("identity size must be positive")
    return tuple(tuple(1.0 if row == column else 0.0 for column in range(size)) for row in range(size))


def matvec(matrix: Matrix, vector: Sequence[float]) -> Vector:
    rows, columns = shape(matrix)
    if len(vector) != columns:
        raise ShapeMismatch(f"matvec expected vector width {columns}, got {len(vector)}")
    ensure_finite_vector(vector)
    output = []
    for row in matrix:
        output.append(math.fsum(value * item for value, item in zip(row, vector)))
    result = tuple(output)
    ensure_finite_vector(result, name="matvec output")
    return result


def matmul(left: Matrix, right: Matrix) -> Matrix:
    left_rows, left_columns = shape(left)
    right_rows, right_columns = shape(right)
    if left_columns != right_rows:
        raise ShapeMismatch(
            f"matmul inner dimensions differ: {left_columns} != {right_rows}"
        )
    columns = tuple(zip(*right))
    result = tuple(
        tuple(math.fsum(a * b for a, b in zip(row, column)) for column in columns)
        for row in left
    )
    if len(result) != left_rows or len(result[0]) != right_columns:
        raise AssertionError("internal matrix multiplication shape error")
    ensure_finite_matrix(result, name="matmul output")
    return result


def add(left: Matrix, right: Matrix) -> Matrix:
    if shape(left) != shape(right):
        raise ShapeMismatch(f"cannot add matrix shapes {shape(left)} and {shape(right)}")
    result = tuple(
        tuple(a + b for a, b in zip(left_row, right_row))
        for left_row, right_row in zip(left, right)
    )
    ensure_finite_matrix(result, name="matrix sum")
    return result


def scale(matrix: Matrix, coefficient: float) -> Matrix:
    ensure_finite(coefficient, name="coefficient")
    result = tuple(tuple(value * coefficient for value in row) for row in matrix)
    ensure_finite_matrix(result, name="scaled matrix")
    return result


def add_vectors(*vectors: Sequence[float]) -> Vector:
    if not vectors:
        raise ShapeMismatch("at least one vector is required")
    width = len(vectors[0])
    if width == 0 or any(len(vector) != width for vector in vectors):
        raise ShapeMismatch("vector widths must match and be non-zero")
    result = tuple(math.fsum(vector[index] for vector in vectors) for index in range(width))
    ensure_finite_vector(result, name="vector sum")
    return result


def max_abs_difference(left: Sequence[float], right: Sequence[float]) -> float:
    if len(left) != len(right):
        raise ShapeMismatch("vector widths differ")
    return max((abs(a - b) for a, b in zip(left, right)), default=0.0)


def transpose(matrix: Matrix) -> Matrix:
    return tuple(tuple(column) for column in zip(*matrix))


def serialize_matrix(matrix: Matrix) -> list[list[float]]:
    return [list(row) for row in matrix]


def serialize_vector(vector: Sequence[float]) -> list[float]:
    return [float(value) for value in vector]
