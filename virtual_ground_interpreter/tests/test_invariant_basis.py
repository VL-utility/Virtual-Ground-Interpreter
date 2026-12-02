"""Hidden-basis invariant blocks and exhaustive joint-eigenspace discovery."""
from dataclasses import replace
import unittest

from vgi.invariant_basis import (
    BasisDiscoveryError,
    certify_common_block_diagonalization,
    discover_joint_eigenspace_blocks,
    verify_common_block_diagonalization,
    verify_joint_eigenspace_discovery,
)
from vgi.linear_quotients import (
    FiniteDimensionalSpace,
    LinearMap,
    PrimeField,
)


def hidden_block_fixture(blocked=False):
    field = PrimeField(5)
    original = FiniteDimensionalSpace("V", 3, field)
    coordinates = FiniteDimensionalSpace("C", 3, field)
    basis_rows = ((1, 0, 1), (0, 1, 1), (1, 1, 0))
    inverse_rows = ((3, 2, 3), (2, 3, 3), (3, 3, 2))
    basis = LinearMap("B", coordinates, original, basis_rows)
    inverse = LinearMap("B^-1", original, coordinates, inverse_rows)
    if blocked:
        # A genuinely non-scalar 2x2 block has no common eigenline for this pair.
        first = ((1, 1, 0), (0, 1, 0), (0, 0, 3))
        second = ((2, 0, 0), (1, 2, 0), (0, 0, 4))
    else:
        first = ((1, 0, 0), (0, 2, 0), (0, 0, 3))
        second = ((2, 0, 0), (0, 3, 0), (0, 0, 4))
    d1 = LinearMap("D1", coordinates, coordinates, first)
    d2 = LinearMap("D2", coordinates, coordinates, second)
    a1 = basis.compose(d1).compose(inverse)
    a2 = basis.compose(d2).compose(inverse)
    columns = ((1, 0, 1), (0, 1, 1), (1, 1, 0))
    return (a1, a2), columns


class HiddenInvariantBasisTests(unittest.TestCase):
    def test_hidden_dense_operators_are_exactly_block_diagonalized(self):
        operators, columns = hidden_block_fixture(blocked=True)
        self.assertTrue(all(
            any(operator.rows[i][j] for i in range(3) for j in range(3) if i != j)
            for operator in operators
        ))
        certificate = certify_common_block_diagonalization(operators, columns, (2, 1))
        self.assertTrue(verify_common_block_diagonalization(operators, certificate))
        self.assertEqual(certificate.block_sizes, (2, 1))
        self.assertEqual(
            certificate.transformed_operators[0].rows,
            ((1, 1, 0), (0, 1, 0), (0, 0, 3)),
        )
        self.assertEqual(
            certificate.transformed_operators[1].rows,
            ((2, 0, 0), (1, 2, 0), (0, 0, 4)),
        )

    def test_invalid_basis_partition_and_tampering_are_refused(self):
        operators, columns = hidden_block_fixture(blocked=True)
        with self.assertRaises(BasisDiscoveryError):
            certify_common_block_diagonalization(operators, columns, (1, 1))
        with self.assertRaises(BasisDiscoveryError):
            certify_common_block_diagonalization(
                operators, ((1, 0, 0), (1, 0, 0), (0, 0, 1)), (2, 1)
            )
        certificate = certify_common_block_diagonalization(operators, columns, (2, 1))
        forged = replace(certificate, block_sizes=(1, 2))
        self.assertFalse(verify_common_block_diagonalization(operators, forged))
        self.assertFalse(verify_common_block_diagonalization((operators[0],), certificate))

    def test_exhaustive_joint_eigenspace_search_finds_hidden_basis(self):
        operators, columns = hidden_block_fixture(blocked=False)
        discovery = discover_joint_eigenspace_blocks(operators)
        self.assertEqual(discovery.status, "complete")
        self.assertEqual(discovery.scanned_projective_points, 31)
        self.assertEqual(discovery.total_projective_points, 31)
        self.assertEqual(discovery.spanned_dimension, 3)
        self.assertIsNotNone(discovery.certificate)
        self.assertTrue(verify_joint_eigenspace_discovery(operators, discovery))
        self.assertEqual(
            tuple(len(item.basis) for item in discovery.eigenspaces),
            (1, 1, 1),
        )
        self.assertTrue(
            verify_common_block_diagonalization(operators, discovery.certificate)
        )

    def test_joint_eigenspaces_group_equal_operator_signatures(self):
        field = PrimeField(5)
        space = FiniteDimensionalSpace("V", 3, field)
        operators = (
            LinearMap("A", space, space, ((1, 0, 0), (0, 1, 0), (0, 0, 3))),
            LinearMap("B", space, space, ((2, 0, 0), (0, 2, 0), (0, 0, 4))),
        )
        discovery = discover_joint_eigenspace_blocks(operators)
        self.assertEqual(discovery.status, "complete")
        self.assertEqual(tuple(len(item.basis) for item in discovery.eigenspaces), (2, 1))
        self.assertEqual(discovery.certificate.block_sizes, (2, 1))
        self.assertTrue(verify_joint_eigenspace_discovery(operators, discovery))

    def test_incomplete_search_does_not_claim_no_invariant_decomposition(self):
        operators, _ = hidden_block_fixture(blocked=True)
        discovery = discover_joint_eigenspace_blocks(operators)
        self.assertEqual(discovery.status, "partial")
        self.assertEqual(discovery.spanned_dimension, 1)
        self.assertIsNone(discovery.certificate)
        self.assertTrue(verify_joint_eigenspace_discovery(operators, discovery))

    def test_modified_discovery_payload_is_rejected(self):
        operators, _ = hidden_block_fixture(blocked=False)
        discovery = discover_joint_eigenspace_blocks(operators)
        forged = replace(discovery, eigenspaces=tuple(reversed(discovery.eigenspaces)))
        self.assertFalse(verify_joint_eigenspace_discovery(operators, forged))

    def test_search_cap_prevents_unbounded_enumeration(self):
        operators, _ = hidden_block_fixture(blocked=False)
        with self.assertRaises(BasisDiscoveryError):
            discover_joint_eigenspace_blocks(operators, max_projective_points=30)

    def test_operator_family_requires_identical_typed_space(self):
        field = PrimeField(5)
        left = FiniteDimensionalSpace("left", 2, field)
        right = FiniteDimensionalSpace("right", 2, field)
        a = LinearMap("A", left, left, ((1, 0), (0, 1)))
        b = LinearMap("B", right, right, ((1, 0), (0, 1)))
        with self.assertRaises(BasisDiscoveryError):
            discover_joint_eigenspace_blocks((a, b))


if __name__ == "__main__":
    unittest.main()
