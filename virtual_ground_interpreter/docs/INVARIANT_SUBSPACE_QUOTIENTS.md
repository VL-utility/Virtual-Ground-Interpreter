# Invariant subspaces, module structure, and quotient operators

**Capability:** exact invariant-subspace certificates and induced quotient operators over finite prime fields.

**Status:** implemented finite-algebra reference; not a Hilbert-space result.

## 1. Mathematical scope

This experiment treats a finite-dimensional vector space V over the prime field GF(p), together with a linear endomorphism

\[
T:V\to V.
\]

The polynomial ring GF(p)[t] acts on V by evaluating t as T. Consequently, a linear subspace M is a GF(p)[t]-submodule exactly when

\[
T(M)\subseteq M.
\]

This is the finite algebraic meaning of an invariant subspace used by this build. The implementation does not claim to decide invariant-subspace existence for arbitrary operators, arbitrary bases, infinite-dimensional spaces, or composite coefficient rings.

The field is explicit. The existing VGI typed-operator layer works over Z/mZ, including composite moduli; that ring must not be silently treated as a field. This module instead validates that p is prime and limits p to 2^31-1 so primality checking remains bounded and deterministic.

## 2. Invariance certificate

A subspace is represented by its canonical reduced-row-echelon basis

\[
B_M=(m_1,\ldots,m_k).
\]

Because T is linear, it is sufficient to check the images of these basis vectors:

\[
T(M)\subseteq M
\quad\Longleftrightarrow\quad
T(m_i)\in M \text{ for every }i.
\]

The certificate binds the exact operator and canonical subspace fingerprints to the list of basis images. Admission independently recomputes each image and tests membership in M. This is exact finite arithmetic, not sampled testing.

The fingerprint is an artifact identity, not a signature, authority token, or proof of where an operator originated.

## 3. Quotient construction

Suppose M is T-invariant. The quotient vector space V/M is well-defined, and the quotient projection

\[
\pi:V\to V/M,\qquad \pi(x)=x+M
\]

admits a unique induced operator

\[
\overline T(x+M)=T(x)+M.
\]

Well-definedness follows directly from invariance: if x-y belongs to M, then T(x)-T(y) belongs to M.

The implementation chooses a deterministic complement only to provide concrete coordinates. It extends a canonical basis of M to a full basis

\[
B=(m_1,\ldots,m_k,c_1,\ldots,c_r),
\qquad r=\dim V-\dim M.
\]

In these coordinates, pi discards the first k coordinates. A section s selects the complement representative, with

\[
\pi s=I_{V/M}.
\]

The induced map is constructed as

\[
\overline T=\pi T s.
\]

The independent verifier checks the basis is invertible, the kernel of pi is exactly M, pi is surjective, and the commuting equation

\[
\boxed{\pi T=\overline T\pi}
\]

holds as an exact matrix identity. The square is also checked on every vector in tests. The induced operator is independent of the selected complement, even though its coordinate matrix depends on the quotient coordinates.

## 4. Observer quotients are sometimes linear quotients

There is a useful exact bridge to VGI's existing predictive quotient.

Consider a finite-dimensional linear dynamical system with one action:

\[
x_{n+1}=Tx_n
\]

and a linear observation

\[
y_n=Hx_n.
\]

Two initial states x and x' produce the same entire future observation stream precisely when

\[
HT^j(x-x')=0
\qquad\text{for every }j\geq0.
\]

Define the unobservable subspace

\[
M_{\mathrm{unobs}}
=
\bigcap_{j\geq0}\ker(HT^j).
\]

By Cayley-Hamilton, powers through n-1 suffice when n=dim(V):

\[
M_{\mathrm{unobs}}
=
\ker
\begin{bmatrix}
H\\
HT\\
\vdots\\
HT^{n-1}
\end{bmatrix}.
\]

This subspace is T-invariant and is the largest T-invariant subspace contained in ker(H). Therefore, two states have identical future outputs exactly when their difference belongs to M_unobs. The full behavioral quotient is then linearly represented by

\[
V/M_{\mathrm{unobs}}.
\]

The test suite constructs the equivalent deterministic VGI transition Ground, computes its observer-relative predictive quotient, and compares its partition against the exact linear quotient. The fixture is finite and exhaustive.

This is a meaningful bridge, but it depends on the system being linear, having a single linear transition map, and exposing a linear observation map over the same field.

## 5. Why the converse does not hold in general

A behavioral quotient need not be a linear quotient.

For example, take identity dynamics on GF(2)^3 and an observer that outputs 1 only at one distinguished state and 0 at all other states. The resulting partition has class sizes 1 and 7.

Cosets of a linear subspace over GF(2) all have equal size, necessarily a power of two. The partition with sizes 1 and 7 cannot be represented as a quotient by a linear subspace.

This negative control is intentional. It prevents VGI's general observer-relative equivalence from being mislabeled as linear invariance.

For multiple actions T_a and a shared linear observation H, the analogous unobservable set is the intersection of kernels of H composed with every finite action word. It is a common invariant subspace for all T_a when the action family is complete. That extension is not implemented here.

## 6. API

The public reference API is in vgi/linear_quotients.py:

- PrimeField and FiniteDimensionalSpace declare GF(p) coordinate spaces.
- LinearMap stores an exact typed matrix.
- LinearSubspace canonicalizes a generating family into RREF.
- certify_invariant_subspace and verify_invariant_subspace_certificate construct and independently check basis-image evidence.
- construct_quotient_operator builds V/M, the quotient projection, a complement section, and the induced operator.
- verify_quotient_operator independently verifies the quotient construction and commuting square.
- observability_matrix and unobservable_subspace compute the finite observability kernel.

Example:

    field = PrimeField(2)
    space = FiniteDimensionalSpace("V", 2, field)
    T = LinearMap("T", space, space, ((1, 1), (0, 1)))
    M = LinearSubspace(space, ((1, 0),))
    quotient = construct_quotient_operator(T, M)
    assert verify_quotient_operator(T, M, quotient)

## 7. Limits and next work

This build does not provide:

- infinite-dimensional topology, completeness, closure, or operator-norm estimates;
- arbitrary Hilbert-space invariant-subspace discovery;
- change-of-basis search for hidden invariant blocks in dense operators;
- classification of invariant subspaces or module decomposition;
- a Lean kernel proof;
- a proof of the submitted manuscript's infinite-dimensional construction.

The next mathematical extension should be exact change-of-basis discovery over finite fields: produce a candidate invertible basis matrix, verify its inverse, and prove that every supplied operator is block triangular or block diagonal in the transformed basis. A later step can compare the resulting module decomposition with the coordinate-support blocks already implemented by GEOMETRY-FIRST-006.

For the paper's proposed Hilbert-space construction, the multiplier factorization gap identified in the research review must be corrected before translating its inductive argument. This finite build is a foundation and a test harness, not a repair or validation of that manuscript.

## 8. Verification

From the package directory:

    python -m unittest discover -s tests -p 'test_linear_quotients.py' -v

The test file includes prime-field validation, invariant and non-invariant controls, quotient commutation checks, zero/full quotient edge cases, tampering refusal, the linear-observer equivalence theorem on a finite fixture, and a behavioral partition that cannot be a linear quotient.
