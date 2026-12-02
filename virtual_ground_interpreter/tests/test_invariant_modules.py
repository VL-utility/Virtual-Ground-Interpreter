"""Regression tests for exhaustive common invariant module decomposition."""
from dataclasses import replace
import unittest

from vgi.invariant_modules import (
    InvariantModuleError,
    discover_common_invariant_decomposition,
    verify_common_invariant_module_decomposition,
)
from vgi.invariant_basis import discover_joint_eigenspace_blocks
from vgi.linear_quotients import FiniteDimensionalSpace, LinearMap, PrimeField


def hidden_irreducible_block():
    field = PrimeField(5)
    original = FiniteDimensionalSpace("V", 3, field)
    coordinates = FiniteDimensionalSpace("C", 3, field)
    basis_rows = ((2, 4, 0), (2, 2, 2), (4, 4, 2))
    inverse_rows = ((2, 4, 1), (3, 3, 2), (0, 1, 2))
    basis_columns = ((2, 2, 4), (4, 2, 4), (0, 2, 2))
    basis = LinearMap("B", coordinates, original, basis_rows)
    inverse = LinearMap("B^-1", original, coordinates, inverse_rows)
    block_operator = LinearMap(
        "irreducible-plus-scalar",
        coordinates,
        coordinates,
        ((0, 3, 0), (1, 0, 0), (0, 0, 1)),
    )
    dense = basis.compose(block_operator).compose(inverse)
    return dense, basis_columns


class InvariantModuleDecompositionTests(unittest.TestCase):
    def test_finds_hidden_irreducible_quadratic_block_without_eigenvectors(self):
        operator, _ = hidden_irreducible_block()
        self.assertTrue(all(value != 0 for row in operator.rows for value in row))

        eigen_search = discover_joint_eigenspace_blocks((operator,))
        self.assertEqual(eigen_search.status, "partial")
        self.assertEqual(eigen_search.spanned_dimension, 1)

        result = discover_common_invariant_decomposition((operator,))
        self.assertEqual(result.status, "decomposable")
        self.assertEqual(result.total_subspaces, 64)
        self.assertEqual(result.enumerated_subspaces, 64)
        self.assertEqual(result.invariant_subspace_counts[1], 1)
        self.assertEqual(result.invariant_subspace_counts[2], 1)
        self.assertEqual(sorted((result.left_subspace.dimension, result.right_subspace.dimension)), [1, 2])
        self.assertTrue(verify_common_invariant_module_decomposition((operator,), result))

    def test_finds_common_split_for_noncommuting_operator_family(self):
        field = PrimeField(5)
        space = FiniteDimensionalSpace("V", 3, field)
        coordinates = FiniteDimensionalSpace("C", 3, field)
        basis_rows = ((1, 0, 1), (0, 1, 1), (1, 1, 0))
        inverse_rows = ((3, 2, 3), (2, 3, 3), (3, 3, 2))
        basis = LinearMap("B", coordinates, space, basis_rows)
        inverse = LinearMap("B^-1", space, coordinates, inverse_rows)
        d1 = LinearMap("D1", coordinates, coordinates,
                       ((1, 1, 0), (0, 1, 0), (0, 0, 3)))
        d2 = LinearMap("D2", coordinates, coordinates,
                       ((2, 0, 0), (1, 2, 0), (0, 0, 4)))
        operators = (basis.compose(d1).compose(inverse),
                     basis.compose(d2).compose(inverse))
        result = discover_common_invariant_decomposition(operators)
        self.assertEqual(result.status, "decomposable")
        self.assertTrue(verify_common_invariant_module_decomposition(operators, result))

    def test_reports_indecomposable_but_not_irreducible_jordan_module(self):
        field = PrimeField(2)
        space = FiniteDimensionalSpace("J", 2, field)
        jordan = LinearMap("Jordan", space, space, ((1, 1), (0, 1)))
        result = discover_common_invariant_decomposition((jordan,))
        self.assertEqual(result.status, "indecomposable")
        self.assertEqual(result.invariant_subspace_counts, (1, 1, 1))
        self.assertTrue(verify_common_invariant_module_decomposition((jordan,), result))
        # The one proper invariant line proves this module is not irreducible.
        self.assertEqual(result.invariant_subspace_counts[1], 1)

    def test_bounded_search_refuses_before_partial_enumeration(self):
        operator, _ = hidden_irreducible_block()
        with self.assertRaises(InvariantModuleError):
            discover_common_invariant_decomposition((operator,), max_subspaces=63)

    def test_tampered_result_is_refused(self):
        operator, _ = hidden_irreducible_block()
        result = discover_common_invariant_decomposition((operator,))
        forged = replace(result, status="indecomposable")
        self.assertFalse(verify_common_invariant_module_decomposition((operator,), forged))


if __name__ == "__main__":
    unittest.main()
