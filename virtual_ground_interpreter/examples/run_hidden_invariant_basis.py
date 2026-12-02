"""Run the hidden-basis decomposition controls with exact finite arithmetic."""
from __future__ import annotations

import json

from vgi import (
    FiniteDimensionalSpace,
    LinearMap,
    PrimeField,
    certify_common_block_diagonalization,
    discover_joint_eigenspace_blocks,
    verify_common_block_diagonalization,
    verify_joint_eigenspace_discovery,
)


def fixtures():
    field = PrimeField(5)
    original = FiniteDimensionalSpace("V", 3, field)
    coordinates = FiniteDimensionalSpace("C", 3, field)
    b_rows = ((1, 0, 1), (0, 1, 1), (1, 1, 0))
    binv_rows = ((3, 2, 3), (2, 3, 3), (3, 3, 2))
    basis = LinearMap("B", coordinates, original, b_rows)
    inverse = LinearMap("B^-1", original, coordinates, binv_rows)

    diagonal = (
        LinearMap("D1-simple", coordinates, coordinates,
                  ((1, 0, 0), (0, 2, 0), (0, 0, 3))),
        LinearMap("D2-simple", coordinates, coordinates,
                  ((2, 0, 0), (0, 3, 0), (0, 0, 4))),
    )
    dense_simultaneous = tuple(basis.compose(item).compose(inverse) for item in diagonal)

    block_operators = (
        LinearMap("D1-blocked", coordinates, coordinates,
                  ((1, 1, 0), (0, 1, 0), (0, 0, 3))),
        LinearMap("D2-blocked", coordinates, coordinates,
                  ((2, 0, 0), (1, 2, 0), (0, 0, 4))),
    )
    dense_blocks = tuple(basis.compose(item).compose(inverse) for item in block_operators)
    basis_columns = ((1, 0, 1), (0, 1, 1), (1, 1, 0))
    return dense_simultaneous, dense_blocks, basis_columns


def main() -> None:
    dense_simultaneous, dense_blocks, basis_columns = fixtures()

    discovered = discover_joint_eigenspace_blocks(dense_simultaneous)
    assert discovered.complete
    assert verify_joint_eigenspace_discovery(dense_simultaneous, discovered)

    supplied_certificate = certify_common_block_diagonalization(
        dense_blocks, basis_columns, (2, 1)
    )
    assert verify_common_block_diagonalization(dense_blocks, supplied_certificate)

    incomplete = discover_joint_eigenspace_blocks(dense_blocks)
    assert incomplete.status == "partial"
    assert verify_joint_eigenspace_discovery(dense_blocks, incomplete)

    report = {
        "schema": "VGI-HiddenInvariantBasis-Demo-1",
        "field": "GF(5)",
        "dimension": 3,
        "simple_family": {
            "original_operators": [item.to_dict() for item in dense_simultaneous],
            "discovery_status": discovered.status,
            "projective_points_scanned": discovered.scanned_projective_points,
            "joint_eigenspace_dimensions": [
                len(item.basis) for item in discovered.eigenspaces
            ],
            "certificate": discovered.certificate.to_dict(),
            "independent_verification": True,
        },
        "non_scalar_block_family": {
            "original_operators": [item.to_dict() for item in dense_blocks],
            "supplied_basis_block_sizes": list(supplied_certificate.block_sizes),
            "transformed_operators": [
                item.to_dict() for item in supplied_certificate.transformed_operators
            ],
            "supplied_basis_verification": True,
            "automatic_joint_eigen_search_status": incomplete.status,
            "automatically_spanned_dimension": incomplete.spanned_dimension,
            "automatic_certificate": None,
        },
        "scope": (
            "Complete joint eigenspace discovery is not a general invariant "
            "direct-sum decomposition algorithm. The supplied-basis verifier "
            "handles arbitrary exact blocks over the declared finite field."
        ),
    }
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
