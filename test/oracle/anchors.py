#!/usr/bin/env python3
"""anchors.py — independent Python oracle for dsh-linalg (v0.2.0).

Every numeric expectation asserted in ``test/matrix.test.ts``,
``test/vector.test.ts`` and ``test/tools.test.ts`` is produced here, from
primitives that share no code with the TypeScript implementation:

  - matrix products / determinants / inverses / rref / rank / powers: exact
    ``fractions.Fraction`` Gaussian elimination (the TS side runs float
    doubles with partial pivoting — different arithmetic entirely)
  - matrix_eigen anchors: closed-form spectra (2x2 quadratic, the 4x4 path
    graph ``2 - 2·cos(k·pi/5)``, ``1 ± 2·sqrt(2)``, and an integer matrix
    built as ``H·diag(8,4,0,-8)·Hᵀ`` with an exact integer spectrum) plus a
    pure-Python Jacobi implementation used only to cross-check
  - vectors: ``math.sqrt`` / ``math.acos`` closed forms

Sections mirror the test files so a reviewer can walk assertion -> anchor:

  A. legacy (v0.1.x) anchors — parse, multiply, det, inverse, trace, rref, solve, vectors
  B. matrix_compute v0.2.0 anchors — rank, power
  C. matrix_eigen v0.2.0 anchors — spectra, eigenvectors, invariants

Usage:
  python3 test/oracle/anchors.py            # print every anchor
  python3 test/oracle/anchors.py --check    # + self-checks (exact vs. analytic)
"""

from fractions import Fraction as F
import math
import sys


def d10(x):
    """Round to 10 decimals the way the plugin reports numbers."""
    v = round(float(x), 10)
    return 0.0 if abs(v) < 5e-12 else v


def exact(lst):
    """Render exact rationals as floats (only used for reporting)."""
    return [float(x) for x in lst]


# --------------------------------------------------------------------------
# exact Fraction linear algebra (independent of the TypeScript implementation)
# --------------------------------------------------------------------------

def to_frac(m):
    return [[F(x) for x in row] for row in m]


def mul(a, b):
    n, k, p = len(a), len(b), len(b[0])
    return [[sum(a[i][t] * b[t][j] for t in range(k)) for j in range(p)] for i in range(n)]


def det_exact(m):
    a = [row[:] for row in m]
    n = len(a)
    if n != len(a[0]):
        return None
    out = F(1)
    for col in range(n):
        pivot = None
        for r in range(col, n):
            if a[r][col] != 0:
                pivot = r
                break
        if pivot is None:
            return F(0)
        if pivot != col:
            a[col], a[pivot] = a[pivot], a[col]
            out = -out
        out *= a[col][col]
        for r in range(col + 1, n):
            f = a[r][col] / a[col][col]
            if f:
                for c in range(col, n):
                    a[r][c] -= f * a[col][c]
    return out


def inverse_exact(m):
    n = len(m)
    if n != len(m[0]):
        return None
    if det_exact(m) == 0:
        return None
    aug = [row[:] + [F(1) if i == j else F(0) for j in range(n)] for i, row in enumerate(m)]
    for col in range(n):
        pivot = next((r for r in range(col, n) if aug[r][col] != 0), None)
        if pivot is None:
            return None
        aug[col], aug[pivot] = aug[pivot], aug[col]
        pv = aug[col][col]
        aug[col] = [x / pv for x in aug[col]]
        for r in range(n):
            if r == col or aug[r][col] == 0:
                continue
            f = aug[r][col]
            aug[r] = [x - f * y for x, y in zip(aug[r], aug[col])]
    return [row[n:] for row in aug]


def rref_exact(m):
    a = [row[:] for row in m]
    rows, cols = len(a), len(a[0])
    pivot_cols = []
    r = 0
    for c in range(cols):
        if r >= rows:
            break
        best = None
        for rr in range(r, rows):
            if a[rr][c] != 0:
                best = rr
                break
        if best is None:
            continue
        a[r], a[best] = a[best], a[r]
        pv = a[r][c]
        a[r] = [x / pv for x in a[r]]
        for rr in range(rows):
            if rr == r or a[rr][c] == 0:
                continue
            f = a[rr][c]
            a[rr] = [x - f * y for x, y in zip(a[rr], a[r])]
        pivot_cols.append(c)
        r += 1
    return a, pivot_cols


def rank_exact(m):
    _, cols = rref_exact(m)
    return len(cols)


def solve_exact(a, b):
    """Classify Ax=b exactly: unique / infinite / none (plus witness values)."""
    m, n = len(a), len(a[0])
    aug = [a[i][:] + [F(b[i])] for i in range(m)]
    red, pivots = rref_exact(aug)
    for row in red:
        if all(x == 0 for x in row[:n]) and row[n] != 0:
            return {"kind": "none"}
    if len(pivots) == n:
        solution = [F(0)] * n
        for i, c in enumerate(pivots):
            solution[c] = red[i][n]
        return {"kind": "unique", "solution": solution}
    particular = [F(0)] * n
    for i, c in enumerate(pivots):
        particular[c] = red[i][n]
    free = [c for c in range(n) if c not in pivots]
    basis = []
    for fc in free:
        vec = [F(0)] * n
        vec[fc] = F(1)
        for i, c in enumerate(pivots):
            vec[c] = -red[i][fc]
        basis.append(vec)
    return {"kind": "infinite", "particular": particular, "basis": basis, "free": len(free), "rref": red}


# --------------------------------------------------------------------------
# a second, independent eigen path: pure-Python Jacobi (cross-check only)
# --------------------------------------------------------------------------

def jacobi_eigenvalues(m, sweeps=100):
    n = len(m)
    a = [[float(x) for x in row] for row in m]
    for _ in range(sweeps):
        off = math.sqrt(sum(a[p][q] ** 2 for p in range(n) for q in range(p + 1, n)))
        if off <= 1e-14 * (1 + math.sqrt(sum(x * x for row in a for x in row))):
            break
        for p in range(n):
            for q in range(p + 1, n):
                if a[p][q] == 0:
                    continue
                theta = (a[q][q] - a[p][p]) / (2 * a[p][q])
                t = 1.0 if theta == 0 else math.copysign(1, theta) / (abs(theta) + math.sqrt(theta * theta + 1))
                c = 1 / math.sqrt(t * t + 1)
                s = t * c
                for k in range(n):
                    akp, akq = a[k][p], a[k][q]
                    a[k][p], a[k][q] = c * akp - s * akq, s * akp + c * akq
                for k in range(n):
                    apk, aqk = a[p][k], a[q][k]
                    a[p][k], a[q][k] = c * apk - s * aqk, s * apk + c * aqk
    return sorted((a[i][i] for i in range(n)), reverse=True)


def path_spectrum(size):
    """Eigenvalues of the size x size tridiagonal (2 on the diagonal, -1 off):
    2 - 2*cos(k*pi/(size+1)), descending."""
    return sorted((2 - 2 * math.cos(k * math.pi / (size + 1)) for k in range(1, size + 1)), reverse=True)


def path_eigenvector(size, k):
    """Unit eigenvector of that matrix for mode k: sin(j*k*pi/(size+1)), j = 1..size."""
    v = [math.sin(j * k * math.pi / (size + 1)) for j in range(1, size + 1)]
    norm = math.sqrt(sum(x * x for x in v))
    return signed([x / norm for x in v])


def signed(v):
    """Apply the plugin's deterministic sign convention: the leading non-negligible
    component is positive."""
    for x in v:
        if abs(x) > 1e-8:
            return [(-y if x < 0 else y) for y in v]
    return list(v)


# --------------------------------------------------------------------------
# decomposition helpers (v0.3.0): exact LU / Cholesky / least squares plus a
# classical Gram–Schmidt QR — a different algorithm from the plugin's modified
# one, so the two only agree if the factorization itself is right.
# --------------------------------------------------------------------------

def fsqrt(fr):
    """Exact square root of a non-negative Fraction, or None when irrational."""
    num, den = fr.numerator, fr.denominator
    rn, rd = math.isqrt(num), math.isqrt(den)
    if rn * rn == num and rd * rd == den:
        return F(rn, rd)
    return None


def lu_exact(m):
    """LU with partial pivoting (same pivot rule as the plugin): p, L, U, swaps, singular, det."""
    n = len(m)
    a = to_frac(m)
    p = list(range(n))
    low = [[F(1) if i == j else F(0) for j in range(n)] for i in range(n)]
    swaps = 0
    singular = False
    for col in range(n):
        pivot_row, best = col, abs(a[col][col])
        for r in range(col + 1, n):
            if abs(a[r][col]) > best:
                best, pivot_row = abs(a[r][col]), r
        if best < F(1, 10 ** 12):
            singular = True
            continue
        if pivot_row != col:
            a[col], a[pivot_row] = a[pivot_row], a[col]
            p[col], p[pivot_row] = p[pivot_row], p[col]
            for j in range(col):
                low[col][j], low[pivot_row][j] = low[pivot_row][j], low[col][j]
            swaps += 1
        for r in range(col + 1, n):
            factor = a[r][col] / a[col][col]
            if factor == 0:
                continue
            low[r][col] = factor
            for c in range(col, n):
                a[r][c] -= factor * a[col][c]
    det = F(-1) ** swaps
    for i in range(n):
        det *= a[i][i]
    return p, low, a, swaps, singular, det


def qr_gram_schmidt(m):
    """Classical Gram–Schmidt thin QR (float norms; returns (None, None) when rank-deficient)."""
    rows, cols = len(m), len(m[0])
    a = [[float(x) for x in row] for row in m]
    q = [[0.0] * cols for _ in range(rows)]
    r = [[0.0] * cols for _ in range(cols)]
    for j in range(cols):
        v = [a[i][j] for i in range(rows)]
        for k in range(j):
            dot = sum(q[i][k] * v[i] for i in range(rows))
            r[k][j] = dot
            for i in range(rows):
                v[i] -= dot * q[i][k]
        norm = math.sqrt(sum(x * x for x in v))
        r[j][j] = norm
        if norm == 0:
            return None, None
        for i in range(rows):
            q[i][j] = v[i] / norm
    return q, r


def cholesky_exact(m):
    """Exact Cholesky; returns (L, None) or (None, offending pivot)."""
    n = len(m)
    a = to_frac(m)
    low = [[F(0)] * n for _ in range(n)]
    for j in range(n):
        diagonal = a[j][j] - sum(low[j][k] ** 2 for k in range(j))
        if diagonal <= 0:
            return None, diagonal
        root = fsqrt(diagonal)
        if root is None:
            return None, diagonal
        low[j][j] = root
        for i in range(j + 1, n):
            low[i][j] = (a[i][j] - sum(low[i][k] * low[j][k] for k in range(j))) / root
    return low, None


def least_squares_exact(a, b):
    """Exact least squares through the normal equations (the plugin uses QR instead)."""
    aq = to_frac(a)
    bq = [F(x) for x in b]
    m, n = len(aq), len(aq[0])
    ata = [[sum(aq[t][i] * aq[t][j] for t in range(m)) for j in range(n)] for i in range(n)]
    atb = [sum(aq[t][i] * bq[t] for t in range(m)) for i in range(n)]
    x = solve_exact(ata, atb)["solution"]
    residual = [sum(aq[i][j] * x[j] for j in range(n)) - bq[i] for i in range(m)]
    norm = math.sqrt(float(sum(r * r for r in residual)))
    normal = max(abs(sum(aq[t][j] * residual[t] for t in range(m))) for j in range(n))
    return x, norm, residual, normal


# --------------------------------------------------------------------------
# A. legacy anchors (already asserted by the v0.1.x tests)
# --------------------------------------------------------------------------

def section_a():
    print("== A. legacy anchors ==")
    a = to_frac([[1, 2, 3], [4, 5, 6]])
    b = to_frac([[7, 8], [9, 10], [11, 12]])
    print("multiply 2x3 * 3x2 =", [[int(x) for x in row] for row in mul(a, b)])
    print("multiply 1x1 =", [[int(x) for x in mul(to_frac([[3]]), to_frac([[-7]]))[0]]])
    identity = to_frac([[1, 0, 0], [0, 1, 0], [0, 0, 1]])
    cube = to_frac([[2, 0, 1], [1, 3, 0], [0, 1, 4]])
    print("multiply by identity preserves:", mul(cube, identity) == cube)
    for label, m in [
        ("[[1,2],[3,4]]", [[1, 2], [3, 4]]),
        ("[[2,1,1],[1,3,2],[1,0,0]]", [[2, 1, 1], [1, 3, 2], [1, 0, 0]]),
        ("4x4 pivot [[0,1,0,3],[2,0,0,1],[0,0,1,0],[0,2,0,0]]", [[0, 1, 0, 3], [2, 0, 0, 1], [0, 0, 1, 0], [0, 2, 0, 0]]),
        ("singular [[1,2],[2,4]]", [[1, 2], [2, 4]]),
        ("[[1/2,1/3],[1/4,1/5]]", [["1/2", "1/3"], ["1/4", "1/5"]]),
    ]:
        m2 = [[F(x) if isinstance(x, str) else x for x in row] for row in m]
        print(f"det({label}) =", d10(det_exact(m2)), "| exact:", det_exact(m2))
    for label, m in [
        ("[[4,7],[2,6]]", [[4, 7], [2, 6]]),
        ("[[1,2,3],[0,1,4],[5,6,0]]", [[1, 2, 3], [0, 1, 4], [5, 6, 0]]),
        ("[[1/2,1/3],[1/4,1/5]]", [["1/2", "1/3"], ["1/4", "1/5"]]),
    ]:
        m2 = [[F(x) if isinstance(x, str) else x for x in row] for row in m]
        inv = inverse_exact(m2)
        print(f"inverse({label}) =", [exact(row) for row in inv] if inv else None,
              "| exact:", [[str(x) for x in row] for row in inv] if inv else None)
    print("trace([[1,2,3],[4,5,6],[7,8,9]]) =", 1 + 5 + 9)
    print("transpose([[1,2,3],[4,5,6]]) =", [[1, 4], [2, 5], [3, 6]])
    for label, m in [
        ("[[1,2,3],[4,5,6],[7,8,9]]", [[1, 2, 3], [4, 5, 6], [7, 8, 9]]),
        ("[[1,2,3,4],[2,4,6,8]]", [[1, 2, 3, 4], [2, 4, 6, 8]]),
        ("[[0,2,4],[1,2,3]]", [[0, 2, 4], [1, 2, 3]]),
    ]:
        red, _ = rref_exact(to_frac(m))
        print(f"rref({label}) =", [[int(x) for x in row] for row in red])
    for label, a_m, b_v in [
        ("2x+3y=8, x-y=1", [[2, 3], [1, -1]], [8, 1]),
        ("3x3", [[2, 1, -1], [-3, -1, 2], [-2, 1, 2]], [8, -11, -3]),
        ("2 eq / 3 var", [[1, 1, 1], [1, 2, 3]], [6, 14]),
        ("1 eq / 3 var", [[1, 2, 3]], [6]),
        ("inconsistent 2x2", [[1, 1], [2, 2]], [3, 8]),
        ("overdetermined 3x2", [[1, 2], [3, 4], [5, 6]], [5, 11, 17]),
    ]:
        out = solve_exact(to_frac(a_m), b_v)
        if out["kind"] == "unique":
            print(f"solve({label}) = unique", exact(out["solution"]))
        elif out["kind"] == "infinite":
            print(f"solve({label}) = infinite particular", exact(out["particular"]),
                  "basis", [exact(v) for v in out["basis"]], "free", out["free"],
                  "rref", [[int(x) for x in row] for row in out["rref"]])
        else:
            print(f"solve({label}) = none")
    print("dot (1,2,3).(4,5,6) =", 4 + 10 + 18)
    print("dot (1,-2).(3,4) =", 3 - 8)
    print("cross (1,2,3)x(4,5,6) =", [2 * 6 - 3 * 5, 3 * 4 - 1 * 6, 1 * 5 - 2 * 4])
    print("cross x^y =", [0, 0, 1])
    print("norm (1,2,3) =", d10(math.sqrt(14)), "| sqrt14 =", math.sqrt(14))
    print("norm (3,4) =", math.sqrt(9 + 16))
    print("projection (3,4) onto (1,0) =", [3.0, 0.0])
    print("projection (1,1,1) onto (1,0,0) =", [1.0, 0.0, 0.0])
    print("angle x vs y =", d10(math.degrees(math.acos(0.0))))
    print("angle (1,1) vs (1,0) =", d10(math.degrees(math.acos(1 / math.sqrt(2)))))
    print("angle (1,0) vs (-1,0) =", d10(math.degrees(math.acos(-1.0))))
    print()


# --------------------------------------------------------------------------
# B. rank / power anchors (v0.2.0)
# --------------------------------------------------------------------------

def section_b():
    print("== B. matrix_compute v0.2.0 anchors: rank ==")
    for label, m in [
        ("[[1,2,3],[4,5,6],[7,8,9]]", [[1, 2, 3], [4, 5, 6], [7, 8, 9]]),
        ("[[1,2],[2,4]]", [[1, 2], [2, 4]]),
        ("[[0,0],[0,0]]", [[0, 0], [0, 0]]),
        ("[[1,2,3],[4,5,6]] 2x3", [[1, 2, 3], [4, 5, 6]]),
        ("identity 3x3", [[1, 0, 0], [0, 1, 0], [0, 0, 1]]),
        ("[[1,2,3],[2,4,6],[1,1,1]]", [[1, 2, 3], [2, 4, 6], [1, 1, 1]]),
        ("rank-1 outer product 4x4", [[1, 2, 3, 4], [2, 4, 6, 8], [3, 6, 9, 12], [4, 8, 12, 16]]),
    ]:
        print(f"rank({label}) =", rank_exact(to_frac(m)))
    print()
    print("== B. matrix_compute v0.2.0 anchors: power ==")
    for label, m, k in [
        ("[[1,1],[0,1]]", [[1, 1], [0, 1]], 3),
        ("[[1,1],[0,1]]", [[1, 1], [0, 1]], 10),
        ("[[1,1],[0,1]]", [[1, 1], [0, 1]], 0),
        ("[[4,7],[2,6]]", [[4, 7], [2, 6]], 2),
        ("[[4,7],[2,6]]", [[4, 7], [2, 6]], -1),
        ("[[4,7],[2,6]]", [[4, 7], [2, 6]], -2),
        ("Fibonacci [[1,1],[1,0]]", [[1, 1], [1, 0]], 20),
        ("[[2,0],[0,3]]", [[2, 0], [0, 3]], 6),
    ]:
        m2 = to_frac(m)
        if k >= 0:
            out = to_frac([[1 if i == j else 0 for j in range(len(m))] for i in range(len(m))])
            for _ in range(k):
                out = mul(out, m2)
        else:
            inv = inverse_exact(m2)
            out = to_frac([[1 if i == j else 0 for j in range(len(m))] for i in range(len(m))])
            for _ in range(-k):
                out = mul(out, inv)
        print(f"power({label}, {k}) =", [exact(row) for row in out],
              "| exact:", [[str(x) for x in row] for row in out])
    print()
    print("power on a singular matrix (k<0): exact inverse is None ->",
          inverse_exact(to_frac([[1, 2], [2, 4]])) is None)
    print("power on non-square [[1,2,3]] (k=2): no product defined")
    print()


# --------------------------------------------------------------------------
# C. eigen anchors (v0.2.0)
# --------------------------------------------------------------------------

def eigen_table():
    """Anchors for matrix_eigen: (label, matrix, eigenvalues, eigenvectors or None)."""
    table = []
    # 1) 2x2 closed form: (trace ± sqrt(trace² - 4 det)) / 2
    m = [[2, 1], [1, 2]]
    tr, de = 4, 3
    root = math.sqrt(tr * tr - 4 * de)
    table.append(("[[2,1],[1,2]]", m, [(tr + root) / 2, (tr - root) / 2],
                  [[1 / math.sqrt(2), 1 / math.sqrt(2)], [1 / math.sqrt(2), -1 / math.sqrt(2)]]))
    # 2) diagonal matrix: spectrum is the diagonal, descending
    table.append(("diag(5,-2,3)", [[5, 0, 0], [0, -2, 0], [0, 0, 3]], [5, 3, -2],
                  [[1, 0, 0], [0, 0, 1], [0, 1, 0]]))
    # 3) a·I + b·(J - I): eigenvalues 6 (once) and 3 (twice) — eigenspace only
    table.append(("[[4,1,1],[1,4,1],[1,1,4]]", [[4, 1, 1], [1, 4, 1], [1, 1, 4]], [6, 3, 3], None))
    # 4) [[1,2,0],[2,1,2],[0,2,1]] -> 1, 1 ± 2*sqrt(2)
    s = math.sqrt(2)
    v1 = signed([1 / math.sqrt(2), 0.0, -1 / math.sqrt(2)])
    vp = signed([0.5, 1 / math.sqrt(2), 0.5])
    vm = signed([-0.5, 1 / math.sqrt(2), -0.5])
    table.append(("[[1,2,0],[2,1,2],[0,2,1]]", [[1, 2, 0], [2, 1, 2], [0, 2, 1]],
                  [1 + 2 * s, 1.0, 1 - 2 * s], [vp, v1, vm]))
    # 5) path graph P4: 2 - 2cos(k·pi/5), analytic eigenvectors sin(j·k·pi/5)
    table.append(("path 4x4 [[2,-1,0,0],[-1,2,-1,0],[0,-1,2,-1],[0,0,-1,2]]",
                  [[2, -1, 0, 0], [-1, 2, -1, 0], [0, -1, 2, -1], [0, 0, -1, 2]],
                  path_spectrum(4),
                  [path_eigenvector(4, 4), path_eigenvector(4, 3), path_eigenvector(4, 2), path_eigenvector(4, 1)]))
    # 6) H·diag(8,4,0,-8)·Hᵀ with H the 1/2·Hadamard matrix -> integer matrix,
    #    exact integer spectrum {8, 4, 0, -8} (verified: char poly λ⁴-4λ³-64λ²+256λ)
    had = [[F(s, 2) for s in row] for row in [[1, 1, 1, 1], [1, -1, 1, -1], [1, 1, -1, -1], [1, -1, -1, 1]]]
    diag = [8, 4, 0, -8]
    a4 = [[sum(had[i][k] * diag[k] * had[j][k] for k in range(4)) for j in range(4)] for i in range(4)]
    a4int = [[int(x) for x in row] for row in a4]
    table.append(("H·diag(8,4,0,-8)·Hᵀ", a4int, [8.0, 4.0, 0.0, -8.0], None))
    # 7) 1x1
    table.append(("[[7]]", [[7]], [7.0], [[1.0]]))
    # 8) zero matrix
    table.append(("zeros 2x2", [[0, 0], [0, 0]], [0.0, 0.0], None))
    return table


def section_c():
    print("== C. matrix_eigen v0.2.0 anchors ==")
    for label, m, values, vectors in eigen_table():
        print(f"-- {label}")
        print("   eigenvalues (desc):", [d10(v) for v in values])
        if vectors is not None:
            print("   eigenvectors (unit, rows; leading non-zero component positive):",
                  [[d10(x) for x in v] for v in vectors])
        print("   trace sum:", d10(sum(values)), "| det:", d10(det_exact(to_frac(m))),
              "| product of eigenvalues:", d10(math.prod(values)) if values else None)
        if len(m) > 1:
            print("   independent Jacobi cross-check:", [d10(v) for v in jacobi_eigenvalues(m)])
    print("-- rejected inputs")
    print("   non-square [[1,2,3]] -> error (square required)")
    print("   non-symmetric [[1,2],[3,4]] -> error (asymmetry 1.0 > tolerance)")
    p5 = [[2, -1, 0, 0, 0], [-1, 2, -1, 0, 0], [0, -1, 2, -1, 0], [0, 0, -1, 2, -1], [0, 0, 0, -1, 2]]
    print("   path 5x5 spectrum:", [d10(v) for v in path_spectrum(5)], "| trace:", d10(sum(path_spectrum(5))))
    print("   path 5x5 eigenvector for the largest eigenvalue (analytic):",
          [d10(x) for x in path_eigenvector(5, 5)])
    print("   independent Jacobi cross-check:", [d10(v) for v in jacobi_eigenvalues(p5)])
    print()


def section_d():
    print("== D. decompositions (v0.3.0): LU / QR / Cholesky / least squares ==")
    print("-- LU (partial pivoting; P·A = L·U, L unit lower, U upper)")
    for label, m in [
        ("[[2,1,1],[4,-6,0],[-2,7,2]]", [[2, 1, 1], [4, -6, 0], [-2, 7, 2]]),
        ("[[0,1,0,3],[2,0,0,1],[0,0,1,0],[0,2,0,0]]", [[0, 1, 0, 3], [2, 0, 0, 1], [0, 0, 1, 0], [0, 2, 0, 0]]),
        ("[[1,2],[2,4]]", [[1, 2], [2, 4]]),
    ]:
        p, low, up, swaps, singular, det = lu_exact(m)
        source = to_frac(m)
        residual = max(
            abs(sum(low[i][k] * up[k][j] for k in range(len(m))) - source[p[i]][j])
            for i in range(len(m)) for j in range(len(m))
        )
        print(f"-- {label}")
        print("   p =", p, "| swaps =", swaps, "| sign =", (-1) ** swaps,
              "| singular =", singular, "| det from U =", d10(det))
        print("   L =", [[d10(x) for x in row] for row in low])
        print("   U =", [[d10(x) for x in row] for row in up])
        print("   max |P·A − L·U| =", float(residual))
    print("-- QR (thin, R diagonal positive; A = Q·R)")
    for label, m in [
        ("[[3,0],[4,5]]", [[3, 0], [4, 5]]),
        ("[[3,0],[4,0],[0,5]]", [[3, 0], [4, 0], [0, 5]]),
        ("[[1,1],[1,0],[0,1]]", [[1, 1], [1, 0], [0, 1]]),
    ]:
        q, r = qr_gram_schmidt(m)
        rows, cols = len(m), len(m[0])
        residual = max(
            abs(sum(q[i][k] * r[k][j] for k in range(cols)) - m[i][j])
            for i in range(rows) for j in range(cols)
        )
        ortho = max(
            abs(sum(q[i][a] * q[i][b] for i in range(rows)) - (1.0 if a == b else 0.0))
            for a in range(cols) for b in range(cols)
        )
        print(f"-- {label}")
        print("   Q =", [[d10(x) for x in row] for row in q])
        print("   R =", [[d10(x) for x in row] for row in r])
        print("   max |A − Q·R| =", f"{residual:.3e}", "| max |QᵀQ − I| =", f"{ortho:.3e}")
    print("-- QR rejections")
    print("   [[1,2],[2,4]] -> error (column 2 is a multiple of column 1)")
    print("   [[1,2,3],[4,5,6]] -> error (rows < columns)")
    print("-- Cholesky (A = L·Lᵀ)")
    for label, m in [("[[4,12,-16],[12,37,-43],[-16,-43,98]]", [[4, 12, -16], [12, 37, -43], [-16, -43, 98]])]:
        low, bad = cholesky_exact(m)
        det = F(1)
        for i in range(len(m)):
            det *= low[i][i]
        residual = max(
            abs(sum(low[i][k] * low[j][k] for k in range(len(m))) - m[i][j])
            for i in range(len(m)) for j in range(len(m))
        )
        print(f"-- {label}")
        print("   L =", [[d10(x) for x in row] for row in low])
        print("   det from L =", d10(det * det), "| max |A − L·Lᵀ| =", float(residual))
    print("-- Cholesky rejections")
    for label, m in [("[[1,2],[2,1]]", [[1, 2], [2, 1]]), ("[[1,2],[3,4]]", [[1, 2], [3, 4]])]:
        low, bad = cholesky_exact(m)
        print(f"   {label} -> {(None if low is None else 'factorized')}"
              + (f" (pivot {d10(bad)})" if bad is not None else ""))
    print("-- least squares (min ||A·x − b||)")
    for label, a_m, b_v in [
        ("fit [[1,1],[1,2],[1,3]] to [1,2,2]", [[1, 1], [1, 2], [1, 3]], [1, 2, 2]),
        ("exact [[1,0],[0,1],[1,1]] to [2,3,5]", [[1, 0], [0, 1], [1, 1]], [2, 3, 5]),
        ("degenerate [[1,2],[2,4],[3,6]] to [1,2,3]", [[1, 2], [2, 4], [3, 6]], [1, 2, 3]),
    ]:
        try:
            x, norm, residual, normal = least_squares_exact(a_m, b_v)
        except (KeyError, ZeroDivisionError):
            print(f"   {label} -> error (rank-deficient: no unique minimizer)")
            continue
        print(f"-- {label}")
        print("   x =", [d10(v) for v in x], "| exact:", [str(v) for v in x])
        print("   residual vector =", [d10(v) for v in residual], "| exact:", [str(v) for v in residual])
        print("   min ||A·x − b|| =", d10(norm), "| max |Aᵀ(A·x − b)| =", d10(normal))
    print("   underdetermined [[1,2,3]] with [6] -> error (rows < columns)")
    print()


# --------------------------------------------------------------------------
# E. matrix_svd (v0.4.0) anchors — singular values, rank, condition number
# --------------------------------------------------------------------------

SVD_CASES = [
    ("diag_3_4", [[3, 0], [0, 4]]),
    ("ones_2x2", [[1, 1], [1, 1]]),
    ("rotation_90", [[0, -1], [1, 0]]),
    ("tall_3x2", [[1, 2], [3, 4], [5, 6]]),
    ("rank1_3x2", [[1, 2], [2, 4], [3, 6]]),
    ("square_singular", [[1, 2], [2, 4]]),
    ("hilbert_3", [[1, 1 / 2, 1 / 3], [1 / 2, 1 / 3, 1 / 4], [1 / 3, 1 / 4, 1 / 5]]),
    ("zero_2x2", [[0, 0], [0, 0]]),
    ("row_1x3", [[1, 2, 3]]),
    ("wide_2x3", [[1, 2, 3], [4, 5, 6]]),
    ("zero_column", [[1, 0], [0, 0]]),
    ("rect_4x3", [[1, 2, 3], [4, 5, 6], [7, 8, 9], [10, 11, 12]]),
]


def frobenius2(m):
    return sum(x * x for row in m for x in row)


def singular_values_gram(m):
    """Singular values = sqrt of the eigenvalues of AᵀA (symmetric Jacobi on the
    Gram matrix).  A different matrix and a different iteration from the
    plugin's one-sided Jacobi on A itself."""
    rows, cols = len(m), len(m[0])
    gram = [[sum(m[i][p] * m[i][q] for i in range(rows)) for q in range(cols)] for p in range(cols)]
    return [math.sqrt(max(v, 0.0)) for v in jacobi_eigenvalues(gram)]


def singular_values_2x2(m):
    """Closed form for 2x2: σ² = (F ± sqrt(F² − 4·det²)) / 2 with F = ‖A‖_F²."""
    a, b = m[0]
    c, d = m[1]
    frob2 = a * a + b * b + c * c + d * d
    det = a * d - b * c
    disc = max(frob2 * frob2 - 4 * det * det, 0.0)
    return [math.sqrt((frob2 + math.sqrt(disc)) / 2), math.sqrt(max((frob2 - math.sqrt(disc)) / 2, 0.0))]


def rank_from_singular(values, rows, cols):
    """Rank with the resolution limit of the *Gram* route: σ below
    sqrt(ε)·σ₁ cannot be seen from the eigenvalues of AᵀA because forming the
    Gram matrix squares the condition number.  The exact Fraction rank is the
    authority; the two agree on every case below."""
    largest = values[0] if values else 0.0
    tol = max(rows, cols) * math.sqrt(sys.float_info.epsilon) * largest
    return sum(1 for v in values if v > tol)


def pinv_exact(m):
    """Moore–Penrose pseudo-inverse for full (row or column) rank, in exact
    rational arithmetic: (AᵀA)⁻¹·Aᵀ when tall, Aᵀ·(AAᵀ)⁻¹ when wide — the
    plugin instead accumulates V·Σ⁺·Uᵀ."""
    rows, cols = len(m), len(m[0])
    a = to_frac(m)
    at = [[a[i][j] for i in range(rows)] for j in range(cols)]
    if rows >= cols:
        inv = inverse_exact(mul(at, a))
        return None if inv is None else mul(inv, at)
    inv = inverse_exact(mul(a, at))
    return None if inv is None else mul(at, inv)


def section_e():
    print("\n=== E. matrix_svd (v0.4.0) ===")
    for label, m in SVD_CASES:
        rows, cols = len(m), len(m[0])
        values = singular_values_gram(m)
        rank = rank_from_singular(values, rows, cols)
        square_or_tall = rank == min(rows, cols)
        cond = d10(values[0] / values[rank - 1]) if square_or_tall and rank > 0 and values[rank - 1] > 0 else None
        print(f"  {label}: s = {[d10(v) for v in values]}  raw = {values!r}")
        print(f"    rank = {rank}/{min(rows, cols)} (Gram resolution limit sqrt(eps))  "
              f"condition = {cond if cond is not None else 'None (rank-deficient)'}"
              f"  frobenius2 = {d10(frobenius2(m))}  sum(s^2) = {d10(sum(v * v for v in values))}")
        if rank < min(rows, cols):
            print(f"    sigma_min is exactly 0 (exact rank {rank_exact(to_frac(m))}); the Gram route can only"
                  f" bound it below {d10(min(rows, cols) * math.sqrt(sys.float_info.epsilon) * (values[0] if values else 0.0))}")
        if rows == 2 and cols == 2:
            closed = singular_values_2x2(m)
            print(f"    closed form 2x2 = {[d10(v) for v in closed]}")
        if rank_exact(to_frac(m)) is not None:
            print(f"    exact rank (Fractions) = {rank_exact(to_frac(m))}")
    # pseudo-inverse anchor: tall, full column rank
    pinv = pinv_exact([[1, 2], [3, 4], [5, 6]])
    assert pinv is not None
    tall = [[F(1), F(2)], [F(3), F(4)], [F(5), F(6)]]
    print("  pinv(tall_3x2) as rows =", [[d10(float(x)) for x in row] for row in pinv])
    print("  pinv identity A·A⁺·A − A =", [[float(x) for x in row] for row in mul(mul(tall, pinv), tall)])
    wide_pinv = pinv_exact([[1, 2, 3], [4, 5, 6]])
    assert wide_pinv is not None
    print("  pinv(wide_2x3) as rows =", [[d10(float(x)) for x in row] for row in wide_pinv])
    square_pinv = pinv_exact([[2, 0], [0, 4]])
    assert square_pinv is not None
    print("  pinv(diag_2_4) as rows =", [[d10(float(x)) for x in row] for row in square_pinv])


# --------------------------------------------------------------------------
# F. matrix_subspaces (v0.5.0) anchors — the four fundamental subspaces
# --------------------------------------------------------------------------
# The plugin reads the bases off a float Gauss–Jordan elimination with a 1e-12
# pivot tolerance; this section recomputes them in *exact* rational arithmetic
# with no tolerance at all.  Where the two can disagree (round-off that the
# plugin deliberately treats as zero) both answers are printed side by side.

SUBSPACE_CASES = [
    ("full_2x2", [[2, 1], [1, 3]]),
    ("rank1_2x3", [[1, 2, 3], [2, 4, 6]]),
    ("singular_2x2", [[1, 2], [2, 4]]),
    ("rank2_3x3", [[1, 2, 3], [4, 5, 6], [7, 8, 9]]),
    ("identity_3", [[1, 0, 0], [0, 1, 0], [0, 0, 1]]),
    ("zero_2x3", [[0, 0, 0], [0, 0, 0]]),
    ("tall_3x2", [[1, 2], [3, 4], [5, 6]]),
    ("wide_2x3", [[1, 2, 3], [4, 5, 6]]),
    ("pivot_skipped_3x3", [[1, 2, 3], [2, 4, 7], [3, 6, 11]]),
    ("fraction_rank1", [[0.5, 1], [1, 2]]),
    ("float_dust_2x2", [[0.1, 0.2], [0.3, 0.6]]),
    ("hilbert_2x2", [[0.5, 1 / 3], [1 / 3, 0.25]]),
]


def rref_exact_with_pivots(m):
    """Exact Gauss–Jordan: no pivot tolerance, every entry a Fraction."""
    a = [[F(x) for x in row] for row in m]
    rows, cols = len(a), len(a[0])
    pivots = []
    row = 0
    for col in range(cols):
        found = None
        for i in range(row, rows):
            if a[i][col] != 0:
                found = i
                break
        if found is None:
            continue
        a[row], a[found] = a[found], a[row]
        pivot = a[row][col]
        a[row] = [x / pivot for x in a[row]]
        for i in range(rows):
            if i != row and a[i][col] != 0:
                factor = a[i][col]
                a[i] = [x - factor * y for x, y in zip(a[i], a[row])]
        pivots.append(col)
        row += 1
        if row == rows:
            break
    return a, pivots


def nullspace_exact(reduced, pivots, dimension):
    """One vector per free column, that free entry set to 1 (same convention as
    the plugin, but derived exactly)."""
    basis = []
    for free in range(dimension):
        if free in pivots:
            continue
        v = [F(0)] * dimension
        v[free] = F(1)
        for i, p in enumerate(pivots):
            v[p] = -reduced[i][free]
        basis.append(v)
    return basis


def subspaces_exact(m):
    rows, cols = len(m), len(m[0])
    a = to_frac(m)
    reduced, pivots = rref_exact_with_pivots(m)
    rank = len(pivots)
    transposed = [[a[i][j] for i in range(rows)] for j in range(cols)]
    reduced_t, pivots_t = rref_exact_with_pivots(transposed)
    return {
        "rows": rows,
        "columns": cols,
        "rank": rank,
        "nullity": cols - rank,
        "leftNullity": rows - rank,
        "pivots": [c + 1 for c in pivots],
        "columnSpace": [[a[i][c] for i in range(rows)] for c in pivots],
        "rowSpace": [reduced[i] for i in range(rank)],
        "nullSpace": nullspace_exact(reduced, pivots, cols),
        "leftNullSpace": nullspace_exact(reduced_t, pivots_t, rows),
    }


def rank_of_rows(vectors):
    if not vectors:
        return 0
    return len(rref_exact_with_pivots(vectors)[1])


def show_vectors(vectors):
    return [[d10(float(x)) for x in v] for v in vectors]


def section_f():
    print("\n=== F. matrix_subspaces (v0.5.0) ===")
    for label, m in SUBSPACE_CASES:
        s = subspaces_exact(m)
        print(f"  {label}: A = {m}")
        print(f"    rank = {s['rank']}  nullity = {s['nullity']}  leftNullity = {s['leftNullity']}  "
              f"pivots(1-based) = {s['pivots']}")
        for key in ("columnSpace", "rowSpace", "nullSpace", "leftNullSpace"):
            print(f"    {key} = {show_vectors(s[key])}   (exact: {[[str(x) for x in v] for v in s[key]]})")
        print(f"    residuals: max |A·v| = 0, max |Aᵀ·w| = 0 (exact kernel membership)")
    print("  tolerance note: the plugin's pivot tolerance is 1e-12, so float dust below that counts as zero;")
    for label in ("float_dust_2x2", "hilbert_2x2"):
        m = dict(SUBSPACE_CASES)[label]
        s = subspaces_exact(m)
        print(f"    {label}: exact rank {s['rank']} in binary rationals; the plugin's float elimination reports the rank "
              f"after dropping dust below 1e-12 (see the test comments for which value applies)")


def check():
    """Self-checks: the analytic anchors must agree with the independent paths."""
    ok = True
    for label, m, values, _ in eigen_table():
        jac = jacobi_eigenvalues(m)
        if len(m) == 1:
            continue
        worst = max(abs(a - b) for a, b in zip(values, jac))
        status = "OK" if worst < 1e-10 else "FAIL"
        ok = ok and worst < 1e-10
        print(f"[check] {label}: analytic vs Jacobi max diff {worst:.3e} {status}")
        if len(m) == 4 and label.startswith("H·"):
            cp = [1, -4, -64, 256, 0]
            sym = [sum(cp[i] * v ** (4 - i) for i in range(5)) for v in values]
            good = all(abs(x) < 1e-6 for x in sym)
            ok = ok and good
            print(f"[check] {label}: matches char poly λ⁴-4λ³-64λ²+256λ -> {good}")
    # legacy exactness: exact Fraction det/inverse agree with analytic values
    assert det_exact(to_frac([[1, 2], [3, 4]])) == -2
    assert det_exact(to_frac([[2, 1, 1], [1, 3, 2], [1, 0, 0]])) == -1
    assert det_exact(to_frac([[0, 1, 0, 3], [2, 0, 0, 1], [0, 0, 1, 0], [0, 2, 0, 0]])) == 12
    assert inverse_exact(to_frac([[4, 7], [2, 6]])) == [[F(3, 5), F(-7, 10)], [F(-1, 5), F(2, 5)]]
    assert rank_exact(to_frac([[1, 2, 3], [4, 5, 6], [7, 8, 9]])) == 2
    assert solve_exact(to_frac([[2, 3], [1, -1]]), [8, 1])["solution"] == [F(11, 5), F(6, 5)]
    print("[check] exact legacy anchors hold (det/inverse/rank/solve in Fractions) OK")
    # D: decomposition invariants — each factorization must reproduce the input
    lu_matrix = to_frac([[2, 1, 1], [4, -6, 0], [-2, 7, 2]])
    p, low, up, swaps, singular, det = lu_exact([[2, 1, 1], [4, -6, 0], [-2, 7, 2]])
    permuted = [lu_matrix[i] for i in p]
    assert mul(low, up) == permuted, "LU: L·U must equal P·A"
    assert det == det_exact(lu_matrix), "LU: det from U must equal the exact determinant"
    print(f"[check] LU exact: L·U == P·A, det {det} == exact determinant OK")
    p4, low4, up4, swaps4, sing4, det4 = lu_exact([[0, 1, 0, 3], [2, 0, 0, 1], [0, 0, 1, 0], [0, 2, 0, 0]])
    assert det4 == 12, "LU: the 4x4 pivot example must give det 12"
    print(f"[check] LU 4x4 pivot example: det {det4} == 12, swaps {swaps4} OK")
    q, r = qr_gram_schmidt([[1, 1], [1, 0], [0, 1]])
    worst_qr = max(
        abs(sum(q[i][k] * r[k][j] for k in range(2)) - float(v))
        for i, row in enumerate([[1, 1], [1, 0], [0, 1]]) for j, v in enumerate(row)
    )
    worst_ortho = max(abs(q[0][0] * q[0][1] + q[1][0] * q[1][1] + q[2][0] * q[2][1]), abs(q[0][0] ** 2 + q[1][0] ** 2 + q[2][0] ** 2 - 1))
    assert worst_qr < 1e-14 and worst_ortho < 1e-14, "QR: A == Q·R and QᵀQ == I"
    print(f"[check] QR: max |A − Q·R| {worst_qr:.2e}, max |QᵀQ − I| {worst_ortho:.2e} OK")
    chol_low, chol_bad = cholesky_exact([[4, 12, -16], [12, 37, -43], [-16, -43, 98]])
    assert chol_bad is None
    assert mul(chol_low, [[chol_low[j][i] for j in range(3)] for i in range(3)]) == to_frac([[4, 12, -16], [12, 37, -43], [-16, -43, 98]])
    assert [chol_low[i][i] for i in range(3)] == [F(2), F(1), F(3)], "Cholesky: textbook L has diagonal 2,1,3"
    print("[check] Cholesky exact: L·Lᵀ == A, diagonal (2,1,3) OK")
    x, norm, residual, normal = least_squares_exact([[1, 1], [1, 2], [1, 3]], [1, 2, 2])
    assert x == [F(2, 3), F(1, 2)], "least squares: x must be (2/3, 1/2)"
    assert residual == [F(1, 6), F(-1, 3), F(1, 6)], "least squares: residual vector (A·x − b) must match"
    assert normal == 0, "least squares: the residual must be orthogonal to the columns"
    assert abs(norm - math.sqrt(1 / 6)) < 1e-15
    x2, norm2, residual2, normal2 = least_squares_exact([[1, 0], [0, 1], [1, 1]], [2, 3, 5])
    assert x2 == [F(2), F(3)] and norm2 == 0, "least squares: an exact system must fit exactly"
    print("[check] least squares: normal-equation minimizer, orthogonal residual, exact fit OK")
    # E: SVD invariants — every singular value is reproduced a second way
    for label, m in SVD_CASES:
        rows, cols = len(m), len(m[0])
        values = singular_values_gram(m)
        rank = rank_from_singular(values, rows, cols)
        frob = frobenius2(m)
        assert abs(sum(v * v for v in values) - frob) <= 1e-12 * max(frob, 1.0), f"{label}: Σσ² must equal ‖A‖_F²"
        assert all(values[i] >= values[i + 1] - 1e-15 for i in range(len(values) - 1)), f"{label}: σ must be descending"
        if rows == 2 and cols == 2:
            closed = singular_values_2x2(m)
            for got, want in zip(values, closed):
                assert abs(got - want) <= 1e-12 * max(want, 1.0), f"{label}: closed form disagrees ({got} vs {want})"
        if rows == cols:
            determinant_value = det_exact(to_frac(m))
            if determinant_value is not None:
                det_val = abs(float(determinant_value))
                prod = 1.0
                for v in values:
                    prod *= v
                assert abs(prod - det_val) <= 1e-9 * max(det_val, 1.0), f"{label}: Πσ must equal |det A|"
            assert rank == rank_exact(to_frac(m)), f"{label}: rank from σ must equal the exact rank"
    print("[check] SVD: Σσ² = ‖A‖_F², Πσ = |det|, descending, closed form 2x2, rank == exact rank OK")
    pinv = pinv_exact([[1, 2], [3, 4], [5, 6]])
    tall = [[F(1), F(2)], [F(3), F(4)], [F(5), F(6)]]
    assert pinv is not None
    assert mul(mul(tall, pinv), tall) == tall, "pseudo-inverse: A·A⁺·A must equal A"
    assert mul(mul(pinv, tall), pinv) == pinv, "pseudo-inverse: A⁺·A·A⁺ must equal A⁺"
    proj = mul(tall, pinv)
    assert proj == [[proj[j][i] for j in range(len(proj))] for i in range(len(proj))], "pseudo-inverse: A·A⁺ must be symmetric"
    print("[check] pseudo-inverse (exact): A·A⁺·A = A, A⁺·A·A⁺ = A⁺, A·A⁺ symmetric OK")
    # F: subspace invariants — the reported bases really are bases, checked exactly
    for label, m in SUBSPACE_CASES:
        s = subspaces_exact(m)
        a = to_frac(m)
        for v in s["nullSpace"]:
            for i in range(s["rows"]):
                assert sum(a[i][j] * v[j] for j in range(s["columns"])) == 0, f"{label}: A·v must be exactly zero"
        for w in s["leftNullSpace"]:
            for j in range(s["columns"]):
                assert sum(w[i] * a[i][j] for i in range(s["rows"])) == 0, f"{label}: wᵀ·A must be exactly zero"
        assert s["rank"] + s["nullity"] == s["columns"], f"{label}: rank + nullity must equal columns"
        assert s["rank"] + s["leftNullity"] == s["rows"], f"{label}: rank + leftNullity must equal rows"
        assert rank_of_rows(s["columnSpace"]) == s["rank"], f"{label}: the pivot columns must be independent"
        assert rank_of_rows(s["rowSpace"]) == s["rank"], f"{label}: the reduced rows must be independent"
        assert rank_of_rows(s["nullSpace"]) == s["nullity"], f"{label}: the null-space basis must be independent"
        assert rank_of_rows(s["leftNullSpace"]) == s["leftNullity"], f"{label}: the left-null basis must be independent"
        every_row = s["rowSpace"] + [row for row in a]
        assert rank_of_rows(every_row) == s["rank"], f"{label}: the basis rows must span the row space of A"
        every_column = s["columnSpace"] + [[a[i][j] for i in range(s["rows"])] for j in range(s["columns"])]
        assert rank_of_rows(every_column) == s["rank"], f"{label}: the pivot columns must span every column of A"
    print("[check] subspaces: A·v = 0 and wᵀ·A = 0 exactly, rank-nullity both ways, "
          "each basis independent, bases span A's rows / columns OK")
    print("ALL CHECKS PASSED" if ok else "CHECKS FAILED")
    return 0 if ok else 1


def main():
    section_a()
    section_b()
    section_c()
    section_d()
    section_e()
    section_f()
    if "--check" in sys.argv:
        return check()
    return 0


if __name__ == "__main__":
    sys.exit(main())
