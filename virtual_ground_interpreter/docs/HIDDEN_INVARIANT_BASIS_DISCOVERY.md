# Hidden invariant decompositions by change of basis

**Capability:** exact certification of common invariant direct sums in a supplied basis, plus bounded exhaustive discovery of simultaneous joint eigenspaces over a finite prime field.

**Status:** finite-field implementation and regression fixtures; not a general invariant-subspace decomposition algorithm.

## 1. Two distinct tasks

A matrix family may look fully coupled in its original coordinates while preserving a direct-sum decomposition in another basis. Let the family be

\[
\mathcal A=(A_1,\ldots,A_r),\qquad A_j:V\to V.
\]

Let B be an invertible change-of-basis matrix whose columns are basis vectors in the original coordinates. In the new coordinates,

\[
A'_j=B^{-1}A_jB.
\]

A proposed partition of the new basis into consecutive blocks of sizes
\(d_1,\ldots,d_k\), with sum n, is a common invariant direct-sum decomposition precisely when every transformed operator is block diagonal for that partition:

\[
(A'_j)_{ab}=0
\quad\text{whenever coordinates }a,b
\text{ belong to different blocks.}
\]

This is a statement about every operator in the declared family, not just their product.

The build separates:

1. **Witness verification:** given B and block sizes, recompute B^{-1}, every conjugated operator, and every cross-block coefficient. This can certify arbitrary non-scalar blocks.
2. **Automatic discovery:** exhaustively enumerate common eigenvectors over the supplied field, group them by their joint eigenvalue tuple, and certify a decomposition only if those joint eigenspaces span the entire space.

The first task is general within the finite typed matrix model. The second is intentionally restricted.

## 2. Exact witness verification

`certify_common_block_diagonalization(operators, basis_columns, block_sizes)` creates a `BasisChangeCertificate`.

It checks:

- all operators are endomorphisms of the same exact named space and prime field;
- B has exactly n columns and is invertible over GF(p);
- the inverse is recomputed by exact finite-field elimination;
- every transformed operator is exactly B^{-1} A_j B;
- every coefficient between distinct blocks is zero.

The transformed diagonal blocks may be arbitrary matrices. They need not be diagonal, scalar, or mutually commuting. Noncommutativity inside a block is allowed.

The independent verifier repeats these checks against the original operator family and certificate. A content fingerprint identifies the exact finite artifact; it does not authenticate an external source or execution.

## 3. Bounded joint-eigenspace discovery

`discover_joint_eigenspace_blocks(operators, max_projective_points=...)` enumerates each projective vector direction once. Every vector is normalized so that its first nonzero coordinate is one.

For a candidate vector v, each operator must satisfy

[
A_jv=lambda_jv.
]

The tuple ((lambda_1,ldots,lambda_r)) identifies a joint eigenspace. All vectors with the same tuple are canonicalized into one RREF basis. Distinct joint eigenspaces are then tested for spanning the full space.

The search has an explicit projective-point cap. For dimension n over GF(p), it inspects

[
rac{p^n-1}{p-1}
]

directions. Requests above the declared cap are refused before enumeration.

The result has two outcomes:

- `complete`: the discovered joint eigenspaces form a full basis. An exact common block-diagonalization certificate is attached.
- `partial`: joint eigenspaces were found, but they do not span. This is not a proof that no invariant direct-sum decomposition exists.

This method detects simultaneous eigenspace decompositions over the current field. It can miss a perfectly valid invariant block decomposition when a block has no common eigenvector over GF(p), when the relevant eigenvalues exist only in a field extension, or when the family has non-semisimple structure. Such cases require a richer module-decomposition algorithm.

## 4. Regression fixtures

The test suite contains three key controls.

### Hidden dense diagonal family

A nontrivial basis B conjugates two diagonal operators into dense matrices in the original coordinates. Exhaustive joint-eigenspace discovery recovers all three hidden one-dimensional eigenspaces and emits a complete change-of-basis certificate.

### Hidden non-scalar 2+1 block family

Two dense original-coordinate matrices are conjugates of operators with a shared 2x2 invariant block and a 1x1 block. The 2x2 restrictions have no common eigenline, so joint-eigenspace discovery reports only a partial result. Supplying the actual hidden basis still yields an exact (2,1) block certificate.

This is the central positive/negative distinction: the verifier handles general blocks, while the current search does not claim to discover them all.

### Refusal controls

The tests reject singular bases, invalid partitions, operators defined over mismatched named spaces, corrupted certificates, and searches exceeding the declared cap.

Run from the package directory:

    python -m unittest discover -s tests -p 'test_invariant_basis.py' -v

## 5. Relationship to existing VGI work

This layer is adjacent to, but distinct from, GEOMETRY-FIRST-006's coordinate-support discovery:

- GEOMETRY-FIRST-006 detects the finest common coordinate-aligned blocks directly from the supplied factor coefficients.
- This build verifies blocks after a supplied change of basis, and discovers the narrower case where a family has a complete joint eigenbasis.
- The linear quotient build represents an invariant subspace M through V/M and checks the induced-operator commuting square.
- VGI's predictive quotient groups states by observer-relative future behavior; it is linear only under additional linear-dynamics and linear-observation assumptions.

These are complementary tools, not interchangeable definitions of invariant structure.

## 6. Next mathematical frontier

The next extension should search for common invariant submodules that are not joint eigenspaces. A disciplined route is:

1. compute candidate invariant cyclic submodules generated by vectors under the algebra generated by the operator family;
2. test whether a candidate has an invariant complement, rather than assuming every invariant subspace splits;
3. construct the restricted operator family on each factor and emit an independent direct-sum certificate;
4. distinguish irreducible factors over GF(p) from factors that split only over a finite extension;
5. preserve an explicit unresolved result whenever the bounded search is incomplete.

The natural algebraic language is a module over the (possibly noncommutative) algebra generated by the operators. For one operator this is an F_p[t]-module; for several operators, the generated algebra records their joint action. A direct-sum decomposition is a semisimple-style property and must not be inferred merely from the existence of one invariant subspace.

No infinite-dimensional Hilbert-space conclusion follows from this finite experiment. The submitted paper's multiplier/factorization gap remains a separate proof obligation.
