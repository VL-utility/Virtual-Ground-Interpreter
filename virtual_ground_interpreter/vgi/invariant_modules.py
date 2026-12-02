"""Bounded exhaustive decomposition into common invariant submodules.

Unlike joint-eigenspace search, this routine enumerates every subspace of a
small finite prime-field vector space. It can therefore detect direct-sum
factors with no eigenvectors over the current field. Its cap is based on the
Gaussian-binomial count of subspaces, and an exhausted negative result means
indecomposable (not irreducible) for the declared operator family and field.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from hashlib import sha256
from itertools import combinations, product
import json
from typing import Any, Iterable

from .invariant_basis import (
    BasisChangeCertificate,
    BasisDiscoveryError,
    certify_common_block_diagonalization,
    verify_common_block_diagonalization,
)
from .linear_quotients import (
    FiniteDimensionalSpace,
    LinearMap,
    LinearSubspace,
    _rank,
)


class InvariantModuleError(ValueError):
    """Invalid operator family or bounded module-decomposition request."""


def _digest(value: Any) -> str:
    try:
        raw = json.dumps(value, sort_keys=True, separators=(",", ":"),
                         ensure_ascii=False, allow_nan=False).encode("utf-8")
    except (TypeError, ValueError) as exc:
        raise InvariantModuleError("cannot fingerprint noncanonical module data") from exc
    return sha256(raw).hexdigest()


def _validate_family(operators: Iterable[LinearMap]) -> tuple[LinearMap, ...]:
    if isinstance(operators, (str, bytes)):
        raise InvariantModuleError("operators must be a nonempty finite sequence")
    try:
        items = tuple(operators)
    except TypeError as exc:
        raise InvariantModuleError("operators must be a nonempty finite sequence") from exc
    if not items or any(not isinstance(item, LinearMap) for item in items):
        raise InvariantModuleError("at least one typed linear map is required")
    first = items[0]
    if not first.is_endomorphism or any(
        not item.is_endomorphism or item.domain != first.domain for item in items
    ):
        raise InvariantModuleError("all maps must be endomorphisms of the same typed space")
    if first.domain.dimension < 1:
        raise InvariantModuleError("module decomposition requires positive dimension")
    return items


def _gaussian_binomial_table(n: int, p: int) -> tuple[tuple[int, ...], ...]:
    """Exact q-binomial coefficients using G(n,k)=G(n-1,k)+q^(n-k)G(n-1,k-1)."""
    rows: list[list[int]] = []
    for dimension in range(n + 1):
        current = [0] * (dimension + 1)
        current[0] = current[dimension] = 1
        if dimension:
            previous = rows[dimension - 1]
            for k in range(1, dimension):
                current[k] = previous[k] + p ** (dimension - k) * previous[k - 1]
        rows.append(current)
    return tuple(tuple(row) for row in rows)


def _all_rref_subspaces(space: FiniteDimensionalSpace):
    """Yield every subspace exactly once in canonical RREF coordinates."""
    n, p = space.dimension, space.field.modulus
    for dimension in range(n + 1):
        for pivots in combinations(range(n), dimension):
            nonpivots = tuple(column for column in range(n) if column not in pivots)
            free_positions = tuple(
                (row, column)
                for row, pivot in enumerate(pivots)
                for column in nonpivots
                if column > pivot
            )
            for values in product(range(p), repeat=len(free_positions)):
                rows = [[0] * n for _ in range(dimension)]
                for row, pivot in enumerate(pivots):
                    rows[row][pivot] = 1
                for (row, column), value in zip(free_positions, values):
                    rows[row][column] = value
                yield LinearSubspace(space, tuple(tuple(row) for row in rows))


def _is_common_invariant(
    operators: tuple[LinearMap, ...], subspace: LinearSubspace,
) -> bool:
    return all(
        subspace.contains(operator.apply(vector))
        for operator in operators
        for vector in subspace.basis
    )


def _analyse(
    operators: tuple[LinearMap, ...],
    max_subspaces: int,
) -> tuple[int, tuple[int, ...], tuple[LinearSubspace, LinearSubspace] | None]:
    space = operators[0].domain
    n, p = space.dimension, space.field.modulus
    table = _gaussian_binomial_table(n, p)
    total = sum(table[n])
    if total > max_subspaces:
        raise InvariantModuleError(
            f"complete search requires {total} subspaces, above cap {max_subspaces}"
        )

    invariant_by_dimension: list[list[LinearSubspace]] = [
        [] for _ in range(n + 1)
    ]
    enumerated = 0
    for candidate in _all_rref_subspaces(space):
        enumerated += 1
        if _is_common_invariant(operators, candidate):
            invariant_by_dimension[candidate.dimension].append(candidate)
    if enumerated != total:
        raise InvariantModuleError("internal enumeration count disagrees with Gaussian-binomial total")

    counts = tuple(len(items) for items in invariant_by_dimension)
    for dimension in range(1, n // 2 + 1):
        complements = invariant_by_dimension[n - dimension]
        for left in invariant_by_dimension[dimension]:
            for right in complements:
                combined = left.basis + right.basis
                if _rank(combined, n, p) == n:
                    return enumerated, counts, (left, right)
    return enumerated, counts, None


@dataclass(frozen=True, slots=True)
class CommonInvariantModuleDecomposition:
    """Exhaustive result for common invariant direct-sum decomposability."""

    status: str
    operator_fingerprints: tuple[str, ...]
    enumerated_subspaces: int
    total_subspaces: int
    invariant_subspace_counts: tuple[int, ...]
    left_subspace: LinearSubspace | None
    right_subspace: LinearSubspace | None
    certificate: BasisChangeCertificate | None
    fingerprint: str = field(init=False)

    def __post_init__(self) -> None:
        object.__setattr__(self, "operator_fingerprints", tuple(self.operator_fingerprints))
        object.__setattr__(self, "invariant_subspace_counts", tuple(self.invariant_subspace_counts))
        object.__setattr__(self, "fingerprint", _digest(self._payload()))

    def _payload(self) -> dict[str, Any]:
        return {
            "schema": "VGI-CommonInvariantModuleDecomposition-1",
            "status": self.status,
            "operator_fingerprints": list(self.operator_fingerprints),
            "enumerated_subspaces": self.enumerated_subspaces,
            "total_subspaces": self.total_subspaces,
            "invariant_subspace_counts": list(self.invariant_subspace_counts),
            "left_subspace": self.left_subspace.to_dict() if self.left_subspace else None,
            "right_subspace": self.right_subspace.to_dict() if self.right_subspace else None,
            "certificate": self.certificate.to_dict() if self.certificate else None,
        }

    def to_dict(self) -> dict[str, Any]:
        return {**self._payload(), "fingerprint": self.fingerprint}


def discover_common_invariant_decomposition(
    operators: Iterable[LinearMap],
    *,
    max_subspaces: int = 10_000,
) -> CommonInvariantModuleDecomposition:
    """Exhaustively decide direct-sum decomposability within a bounded GF(p) space.

    A decomposable result includes invariant summands M,N with V=M direct-sum N.
    An indecomposable result means exhaustive search found no such pair over
    the declared field. It does not mean the module has no nonzero proper
    invariant subspaces; such subspaces may simply have no invariant complement.
    """
    items = _validate_family(operators)
    if type(max_subspaces) is not int or max_subspaces < 1:
        raise InvariantModuleError("max_subspaces must be a positive exact integer")
    enumerated, counts, pair = _analyse(items, max_subspaces)
    n = items[0].domain.dimension
    p = items[0].field.modulus
    total = sum(_gaussian_binomial_table(n, p)[n])
    if pair is None:
        return CommonInvariantModuleDecomposition(
            "indecomposable", tuple(op.fingerprint for op in items),
            enumerated, total, counts, None, None, None,
        )
    left, right = pair
    columns = left.basis + right.basis
    certificate = certify_common_block_diagonalization(
        items, columns, (left.dimension, right.dimension)
    )
    return CommonInvariantModuleDecomposition(
        "decomposable", tuple(op.fingerprint for op in items),
        enumerated, total, counts, left, right, certificate,
    )


def verify_common_invariant_module_decomposition(
    operators: Iterable[LinearMap],
    result: CommonInvariantModuleDecomposition,
    *,
    max_subspaces: int = 10_000,
) -> bool:
    """Re-enumerate all subspaces and independently admit the decomposition status."""
    try:
        items = _validate_family(operators)
        if type(max_subspaces) is not int or max_subspaces < 1:
            return False
        if not isinstance(result, CommonInvariantModuleDecomposition):
            return False
        if result.operator_fingerprints != tuple(op.fingerprint for op in items):
            return False
        enumerated, counts, pair = _analyse(items, max_subspaces)
        n, p = items[0].domain.dimension, items[0].field.modulus
        total = sum(_gaussian_binomial_table(n, p)[n])
        if (result.enumerated_subspaces != enumerated or result.total_subspaces != total
                or result.invariant_subspace_counts != counts):
            return False
        if result.status == "indecomposable":
            if pair is not None or any(
                value is not None for value in (
                    result.left_subspace, result.right_subspace, result.certificate
                )
            ):
                return False
        elif result.status == "decomposable":
            if pair is None or result.left_subspace is None or result.right_subspace is None:
                return False
            left, right = result.left_subspace, result.right_subspace
            if (left != pair[0] or right != pair[1]
                    or left.ambient != items[0].domain or right.ambient != items[0].domain):
                return False
            if not _is_common_invariant(items, left) or not _is_common_invariant(items, right):
                return False
            if _rank(left.basis + right.basis, n, p) != n:
                return False
            if result.certificate is None:
                return False
            if result.certificate.basis_columns != left.basis + right.basis:
                return False
            if result.certificate.block_sizes != (left.dimension, right.dimension):
                return False
            if not verify_common_block_diagonalization(items, result.certificate):
                return False
        else:
            return False
        return result.fingerprint == _digest(result._payload())
    except (InvariantModuleError, BasisDiscoveryError, ValueError, TypeError, AttributeError):
        return False
