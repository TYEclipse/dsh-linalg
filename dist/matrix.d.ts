/**
 * dsh-linalg matrix core: parsing, validation, and exact-ish numeric linear
 * algebra on plain JSON matrices (number[][]).
 *
 * All arithmetic uses Gaussian elimination with partial pivoting. Every
 * output number is rounded to `roundPlaces` decimals (default 10) and values
 * whose absolute magnitude falls below 5e-12 are snapped to zero, so results
 * are deterministic and free of floating-point dust.
 *
 * @module dsh-linalg/matrix
 */
export type Matrix = number[][];
export interface MatrixError {
    valid: false;
    error: string;
}
/** Structural validation result: either a cleaned matrix or an error message. */
export declare function parseMatrix(input: unknown, maxDim: number, roundPlaces: number): {
    matrix: Matrix;
} | {
    error: string;
};
/** Round to `roundPlaces` decimals and snap near-zero values to exactly 0. */
export declare function cleanValue(v: number, roundPlaces: number): number;
/** Deep-clean every entry of a matrix (used after elimination steps). */
export declare function cleanMatrix(m: Matrix, roundPlaces: number): Matrix;
export declare function rowsOf(m: Matrix): number;
export declare function colsOf(m: Matrix): number;
/** Matrix product A·B; returns null when dimensions are incompatible. */
export declare function multiply(a: Matrix, b: Matrix): Matrix | null;
export declare function transpose(m: Matrix): Matrix;
export declare function trace(m: Matrix): number | null;
/**
 * Determinant via Gaussian elimination with partial pivoting.
 * Returns the determinant (0 for exactly-singular matrices within pivot
 * tolerance) or null when the matrix is not square.
 */
export declare function determinant(m: Matrix, roundPlaces: number): number | null;
/** Inverse via Gauss–Jordan with partial pivoting; null when non-square or singular. */
export declare function inverse(m: Matrix, roundPlaces: number): Matrix | null;
/** Reduced row echelon form via Gauss–Jordan with partial pivoting. */
export declare function rref(m: Matrix, roundPlaces: number): Matrix;
/** Rank = number of non-zero rows in the reduced row echelon form. */
export declare function rankOf(m: Matrix, roundPlaces: number): number;
/** Outcome of an integer matrix power: either the product or a reason it is undefined. */
export type PowerOutcome = {
    matrix: Matrix;
} | {
    error: string;
};
/**
 * Integer matrix power A^k (k = 0 gives the identity, k < 0 inverts first).
 * Uses binary exponentiation; the exponent is capped by the caller's schema.
 */
export declare function power(m: Matrix, k: number, roundPlaces: number): PowerOutcome;
export type SolveKind = 'unique' | 'infinite' | 'none';
export interface SolveOutcome {
    kind: SolveKind;
    /** Unique solution vector (kind === 'unique'). */
    solution?: number[];
    /** Particular solution with free variables set to zero (kind === 'infinite'). */
    particular?: number[];
    /** Basis vectors spanning the null space (kind === 'infinite'). */
    nullspaceBasis?: number[][];
    /** Number of free variables (kind === 'infinite'). */
    freeVariableCount?: number;
    /** Reduced row echelon form of the augmented matrix [A|b]. */
    rref?: Matrix;
    /** Human-readable explanation for 'none' / 'infinite'. */
    message?: string;
}
/**
 * Solve the linear system Ax = b.
 * Returns { error } on structurally invalid input, otherwise a SolveOutcome.
 */
export declare function solve(a: Matrix, b: number[], roundPlaces: number): {
    error: string;
} | SolveOutcome;
/** Spectrum of a real symmetric matrix, as produced by {@link eigenSymmetric}. */
export interface EigenOutcome {
    /** Eigenvalues in descending order. */
    eigenvalues: number[];
    /** Eigenvectors as ROWS in the same order (row i belongs to eigenvalue i), each unit length. */
    eigenvectors: Matrix;
    /** Number of Jacobi rotations applied. */
    rotations: number;
    /** Largest |A·v − λ·v| entry over all eigenpairs (honest accuracy report). */
    maxResidual: number;
    /** Sum of the eigenvalues — equals the trace, kept as a self-check. */
    traceSum: number;
}
/**
 * Eigen-decomposition of a real symmetric matrix via the cyclic Jacobi method.
 *
 * Returns { error } when the matrix is not square, is not symmetric within
 * tolerance, or fails to converge — it never fabricates a spectrum.
 * `roundPlaces` only affects the reported numbers; the iteration itself runs
 * in full double precision.
 */
export declare function eigenSymmetric(m: Matrix, roundPlaces: number): {
    error: string;
} | EigenOutcome;
/** Outcome of an LU factorization with partial pivoting: P·A = L·U. */
export interface LuOutcome {
    /** Row order of the permutation: row i of P·A is row p[i] of A. */
    p: number[];
    /** Unit lower triangular factor (unit diagonal). */
    l: Matrix;
    /** Upper triangular factor. */
    u: Matrix;
    /** Number of row swaps performed. */
    swaps: number;
    /** +1 when the swap count is even, −1 otherwise (sign of the determinant). */
    sign: number;
    /** True when some pivot column was numerically zero — the matrix is singular. */
    singular: boolean;
    /** sign × product of the U diagonal (self-check against {@link determinant}). */
    determinant: number;
    /** max |P·A − L·U| over every entry (raw doubles, then rounded once). */
    residual: number;
}
/**
 * LU factorization with partial pivoting: P·A = L·U, L unit lower triangular,
 * U upper triangular. Singular matrices are still factored — zero pivot columns
 * are left untouched (factors stay 0) and reported through `singular`, so callers
 * never receive a silently wrong factor pair.
 */
export declare function luDecompose(m: Matrix, roundPlaces: number): LuOutcome | {
    error: string;
};
export interface QrOutcome {
    /** Thin Q (m×n): its columns are orthonormal. */
    q: Matrix;
    /** Upper triangular R (n×n) with a positive diagonal. */
    r: Matrix;
    /** max |A − Q·R| over every entry. */
    residual: number;
    /** max |QᵀQ − I| over every entry (how orthogonal Q really is). */
    orthogonality: number;
}
/** Thin QR decomposition of an m×n matrix with m ≥ n; A = Q·R. */
export declare function qrDecompose(m: Matrix, roundPlaces: number): QrOutcome | {
    error: string;
};
export interface CholeskyOutcome {
    /** Lower triangular factor with a positive diagonal. */
    l: Matrix;
    /** det(A) from the factor: (∏ L_ii)². */
    determinant: number;
    /** max |A − L·Lᵀ| over every entry. */
    residual: number;
}
/**
 * Cholesky factorization A = L·Lᵀ for a symmetric positive definite matrix.
 * Asymmetric input, or a non-positive pivot at step k, is reported as an error
 * naming the entry / pivot — never as a partial factor.
 */
export declare function choleskyDecompose(m: Matrix, roundPlaces: number): CholeskyOutcome | {
    error: string;
};
export interface LeastSquaresOutcome {
    /** The minimizer of ||A·x − b||. */
    solution: number[];
    /** The minimum itself: ||A·x − b||. */
    residualNorm: number;
    /** max |Aᵀ(A·x − b)| — zero (to tolerance) proves x really is the minimizer. */
    normalEquationsResidual: number;
    /** Number of columns (all of them are independent when no error is returned). */
    columns: number;
    /** Number of rows. */
    rows: number;
}
/**
 * Least-squares solution of a tall system (m ≥ n) via the thin QR
 * factorization: x = R⁻¹·Qᵀ·b. Rank-deficient input is reported as an error —
 * the minimizer is then not unique and is not guessed.
 */
export declare function leastSquares(a: Matrix, b: number[], roundPlaces: number): LeastSquaresOutcome | {
    error: string;
};
export interface SvdOutcome {
    /** Number of rows of the input. */
    rows: number;
    /** Number of columns of the input. */
    columns: number;
    /** Every singular value, descending (one per column of the input). */
    singularValues: number[];
    /** How many singular values exceed the rank tolerance. */
    rank: number;
    /** True when rank < min(rows, columns). */
    singular: boolean;
    /** Left singular vectors of the non-zero singular values, as COLUMNS (rows × rank). */
    u: Matrix;
    /** Right singular vectors of the non-zero singular values, as COLUMNS (columns × rank). */
    v: Matrix;
    /** max |A − U·Σ·Vᵀ| over the retained rank (honest accuracy report). */
    residual: number;
    /** max entry of |UᵀU − I| and |VᵀV − I| (should be ~0). */
    orthogonality: number;
    /** Sweeps of the one-sided Jacobi iteration actually performed. */
    sweeps: number;
    /** Column-pair rotations applied. */
    rotations: number;
    /** σ₁/σ_rank — present only when the matrix has full rank (a singular matrix has no finite value). */
    conditionNumber?: number;
    /** Moore–Penrose pseudo-inverse A⁺ (columns × rows), only when requested. */
    pseudoInverse?: Matrix;
    /** max |A·A⁺·A − A| — zero (to tolerance) proves the pseudo-inverse satisfies the defining identity. */
    pseudoInverseResidual?: number;
    /** Present when a quantity is deliberately absent (e.g. the condition number of a singular matrix). */
    note?: string;
}
/**
 * Singular value decomposition A = U·Σ·Vᵀ via the one-sided Jacobi method:
 * pairs of columns are rotated until they are mutually orthogonal, so the
 * column norms are the singular values and the accumulated rotations are the
 * right singular vectors. Rank comes from the usual σ > max(m,n)·ε·σ₁
 * tolerance; a rank-deficient matrix gets no condition number (the honest
 * answer is "infinite", not a huge number).
 *
 * `roundPlaces` only affects reported numbers; the iteration runs in full
 * double precision.
 */
export declare function svdDecompose(m: Matrix, roundPlaces: number, wantPseudoInverse?: boolean): SvdOutcome | {
    error: string;
};
/** Outcome of the four-fundamental-subspaces description of a matrix. */
export interface SubspacesOutcome {
    rows: number;
    columns: number;
    /** Pivot count of the row-reduced form (numerical rank at the pivot tolerance). */
    rank: number;
    /** dim N(A) = columns − rank. */
    nullity: number;
    /** dim N(Aᵀ) = rows − rank. */
    leftNullity: number;
    /** 1-based column indices that carry a pivot (the independent columns of A). */
    pivotColumns: number[];
    /** Basis of C(A): the pivot columns of A itself, one vector per row. */
    columnSpace: Matrix;
    /** Basis of C(Aᵀ) = R(A): the non-zero rows of the reduced form, one vector per row. */
    rowSpace: Matrix;
    /** Basis of N(A): one vector per free column, that free entry set to 1. */
    nullSpace: Matrix;
    /** Basis of N(Aᵀ), the left null space: vectors w with wᵀ·A = 0, one per row. */
    leftNullSpace: Matrix;
    /** max |A·v| over the null-space basis (unrounded basis; ~0 proves A·v = 0). */
    maxAbsANull: number;
    /** max |Aᵀ·w| over the left-null-space basis (~0 proves wᵀ·A = 0). */
    maxAbsAtLeftNull: number;
    /** Pivot tolerance that decides "numerically zero" (same 1e-12 as the other tools). */
    tolerance: number;
    /** Present only when the matrix is rank-deficient. */
    note?: string;
}
/**
 * The four fundamental subspaces of A (m×n): column space, row space, null
 * space and left null space, each with a basis, plus the two measured
 * residuals that make the "these vectors really are in the kernel" claim
 * checkable. Rank comes from the pivot count at tolerance 1e-12, so rank is
 * the *numerical* rank: a difference below the tolerance is treated as zero
 * (see the note on the outcome).
 */
export declare function subspaces(m: Matrix, roundPlaces: number): {
    error: string;
} | SubspacesOutcome;
//# sourceMappingURL=matrix.d.ts.map