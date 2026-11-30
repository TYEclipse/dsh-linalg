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

export type Matrix = number[][]

export interface MatrixError {
  valid: false
  error: string
}

/** Structural validation result: either a cleaned matrix or an error message. */
export function parseMatrix(input: unknown, maxDim: number, roundPlaces: number): { matrix: Matrix } | { error: string } {
  if (!Array.isArray(input) || input.length === 0) return { error: 'matrix must be a non-empty array of rows (number[][])' }
  if (input.length > maxDim) return { error: `matrix has ${input.length} rows; maximum is ${maxDim}` }
  const rows: Matrix = []
  let cols = -1
  for (let i = 0; i < input.length; i++) {
    const row = input[i]
    if (!Array.isArray(row) || row.length === 0) return { error: `row ${i} must be a non-empty array of numbers` }
    if (cols === -1) cols = row.length
    else if (row.length !== cols) return { error: `row ${i} has ${row.length} entries; expected ${cols} (matrix must be rectangular)` }
    if (cols > maxDim) return { error: `matrix has ${cols} columns; maximum is ${maxDim}` }
    const cleanRow: number[] = []
    for (let j = 0; j < row.length; j++) {
      const v = row[j]
      if (typeof v !== 'number' || !Number.isFinite(v)) return { error: `entry at row ${i} column ${j} is not a finite number` }
      cleanRow.push(cleanValue(v, roundPlaces))
    }
    rows.push(cleanRow)
  }
  return { matrix: rows }
}

/** Round to `roundPlaces` decimals and snap near-zero values to exactly 0. */
export function cleanValue(v: number, roundPlaces: number): number {
  if (!Number.isFinite(v)) return v
  const factor = 10 ** roundPlaces
  let out = Math.round(v * factor) / factor
  if (Math.abs(out) < 5e-12) out = 0
  return out === 0 ? 0 : out // kill negative zero
}

/** Deep-clean every entry of a matrix (used after elimination steps). */
export function cleanMatrix(m: Matrix, roundPlaces: number): Matrix {
  return m.map((row) => row.map((v) => cleanValue(v, roundPlaces)))
}

export function rowsOf(m: Matrix): number {
  return m.length
}

export function colsOf(m: Matrix): number {
  return m[0]?.length ?? 0
}

/** Matrix product A·B; returns null when dimensions are incompatible. */
export function multiply(a: Matrix, b: Matrix): Matrix | null {
  const ra = rowsOf(a)
  const ca = colsOf(a)
  const cb = colsOf(b)
  if (ca !== rowsOf(b)) return null
  const out: Matrix = []
  for (let i = 0; i < ra; i++) {
    const row: number[] = []
    for (let j = 0; j < cb; j++) {
      let sum = 0
      for (let k = 0; k < ca; k++) {
        sum += (a[i]?.[k] ?? 0) * (b[k]?.[j] ?? 0)
      }
      row.push(sum)
    }
    out.push(row)
  }
  return out
}

export function transpose(m: Matrix): Matrix {
  const r = rowsOf(m)
  const c = colsOf(m)
  const out: Matrix = []
  for (let j = 0; j < c; j++) {
    const row: number[] = []
    for (let i = 0; i < r; i++) row.push(m[i]?.[j] ?? 0)
    out.push(row)
  }
  return out
}

export function trace(m: Matrix): number | null {
  if (rowsOf(m) !== colsOf(m)) return null
  let sum = 0
  for (let i = 0; i < rowsOf(m); i++) sum += m[i]?.[i] ?? 0
  return sum
}

/**
 * Determinant via Gaussian elimination with partial pivoting.
 * Returns the determinant (0 for exactly-singular matrices within pivot
 * tolerance) or null when the matrix is not square.
 */
export function determinant(m: Matrix, roundPlaces: number): number | null {
  const n = rowsOf(m)
  if (n !== colsOf(m)) return null
  const a: Matrix = m.map((row) => [...row])
  let det = 1
  for (let col = 0; col < n; col++) {
    // partial pivoting: largest magnitude in this column at/under diagonal
    let pivotRow = col
    let best = Math.abs(a[col]?.[col] ?? 0)
    for (let r = col + 1; r < n; r++) {
      const mag = Math.abs(a[r]?.[col] ?? 0)
      if (mag > best) {
        best = mag
        pivotRow = r
      }
    }
    if (pivotRow !== col) {
      const tmp = a[pivotRow]!
      a[pivotRow] = a[col]!
      a[col] = tmp
      det = -det
    }
    const pivot = a[col]?.[col] ?? 0
    if (Math.abs(pivot) < 1e-12) return 0
    det *= pivot
    for (let r = col + 1; r < n; r++) {
      const factor = (a[r]?.[col] ?? 0) / pivot
      if (factor === 0) continue
      for (let c = col; c < n; c++) {
        a[r]![c] = (a[r]?.[c] ?? 0) - factor * (a[col]?.[c] ?? 0)
      }
    }
  }
  return cleanValue(det, roundPlaces)
}

/** Inverse via Gauss–Jordan with partial pivoting; null when non-square or singular. */
export function inverse(m: Matrix, roundPlaces: number): Matrix | null {
  const n = rowsOf(m)
  if (n !== colsOf(m)) return null
  // augmented [A | I]
  const aug: Matrix = m.map((row, i) => {
    const identityRow: number[] = Array.from({ length: n }, (_, j) => (j === i ? 1 : 0))
    return [...row, ...identityRow]
  })
  for (let col = 0; col < n; col++) {
    let pivotRow = col
    let best = Math.abs(aug[col]?.[col] ?? 0)
    for (let r = col + 1; r < n; r++) {
      const mag = Math.abs(aug[r]?.[col] ?? 0)
      if (mag > best) {
        best = mag
        pivotRow = r
      }
    }
    if (pivotRow !== col) {
      const tmp = aug[pivotRow]!
      aug[pivotRow] = aug[col]!
      aug[col] = tmp
    }
    const pivot = aug[col]?.[col] ?? 0
    if (Math.abs(pivot) < 1e-12) return null // singular
    for (let c = 0; c < 2 * n; c++) aug[col]![c] = (aug[col]?.[c] ?? 0) / pivot
    for (let r = 0; r < n; r++) {
      if (r === col) continue
      const factor = aug[r]?.[col] ?? 0
      if (factor === 0) continue
      for (let c = 0; c < 2 * n; c++) {
        aug[r]![c] = (aug[r]?.[c] ?? 0) - factor * (aug[col]?.[c] ?? 0)
      }
    }
  }
  return cleanMatrix(aug.map((row) => row.slice(n)), roundPlaces)
}

/** Reduced row echelon form via Gauss–Jordan with partial pivoting. */
export function rref(m: Matrix, roundPlaces: number): Matrix {
  const a: Matrix = m.map((row) => [...row])
  const rows = rowsOf(a)
  const cols = colsOf(a)
  let pivotCol = 0
  for (let pivotRow = 0; pivotRow < rows && pivotCol < cols; pivotRow++) {
    // find best pivot in this column at/under current row
    let bestRow = pivotRow
    let best = Math.abs(a[pivotRow]?.[pivotCol] ?? 0)
    for (let r = pivotRow + 1; r < rows; r++) {
      const mag = Math.abs(a[r]?.[pivotCol] ?? 0)
      if (mag > best) {
        best = mag
        bestRow = r
      }
    }
    if (best < 1e-12) {
      pivotCol++
      pivotRow-- // no pivot in this column; stay on this row for the next column
      continue
    }
    if (bestRow !== pivotRow) {
      const tmp = a[bestRow]!
      a[bestRow] = a[pivotRow]!
      a[pivotRow] = tmp!
    }
    const pivot = a[pivotRow]?.[pivotCol] ?? 1
    for (let c = pivotCol; c < cols; c++) a[pivotRow]![c] = (a[pivotRow]?.[c] ?? 0) / pivot
    for (let r = 0; r < rows; r++) {
      if (r === pivotRow) continue
      const factor = a[r]?.[pivotCol] ?? 0
      if (factor === 0) continue
      for (let c = pivotCol; c < cols; c++) {
        a[r]![c] = (a[r]?.[c] ?? 0) - factor * (a[pivotRow]?.[c] ?? 0)
      }
    }
    pivotCol++
  }
  return cleanMatrix(a, roundPlaces)
}

/** Rank = number of non-zero rows in the reduced row echelon form. */
export function rankOf(m: Matrix, roundPlaces: number): number {
  let rank = 0
  for (const row of rref(m, roundPlaces)) {
    if (row.some((v) => v !== 0)) rank++
  }
  return rank
}

/** Outcome of an integer matrix power: either the product or a reason it is undefined. */
export type PowerOutcome = { matrix: Matrix } | { error: string }

/**
 * Integer matrix power A^k (k = 0 gives the identity, k < 0 inverts first).
 * Uses binary exponentiation; the exponent is capped by the caller's schema.
 */
export function power(m: Matrix, k: number, roundPlaces: number): PowerOutcome {
  const n = rowsOf(m)
  if (n !== colsOf(m)) return { error: `power requires a square matrix; got ${n}x${colsOf(m)}` }
  if (!Number.isInteger(k)) return { error: `exponent must be an integer; got ${k}` }
  if (Math.abs(k) > 64) return { error: `exponent must be between -64 and 64; got ${k}` }
  let base: Matrix = cleanMatrix(m, roundPlaces)
  let exp = k
  if (k < 0) {
    const inv = inverse(base, roundPlaces)
    if (inv === null) return { error: 'negative exponents need an invertible matrix; this one is singular (or numerically singular)' }
    base = inv
    exp = -k
  }
  let result: Matrix = Array.from({ length: n }, (_, i) => Array.from({ length: n }, (_, j) => (i === j ? 1 : 0)))
  while (exp > 0) {
    if (exp % 2 === 1) result = multiply(result, base) as Matrix
    exp = Math.floor(exp / 2)
    if (exp > 0) base = multiply(base, base) as Matrix
  }
  for (const row of result) {
    for (const v of row) {
      if (!Number.isFinite(v)) return { error: `result overflowed to a non-finite value for exponent ${k}` }
    }
  }
  return { matrix: cleanMatrix(result, roundPlaces) }
}

export type SolveKind = 'unique' | 'infinite' | 'none'

export interface SolveOutcome {
  kind: SolveKind
  /** Unique solution vector (kind === 'unique'). */
  solution?: number[]
  /** Particular solution with free variables set to zero (kind === 'infinite'). */
  particular?: number[]
  /** Basis vectors spanning the null space (kind === 'infinite'). */
  nullspaceBasis?: number[][]
  /** Number of free variables (kind === 'infinite'). */
  freeVariableCount?: number
  /** Reduced row echelon form of the augmented matrix [A|b]. */
  rref?: Matrix
  /** Human-readable explanation for 'none' / 'infinite'. */
  message?: string
}

/**
 * Solve the linear system Ax = b.
 * Returns { error } on structurally invalid input, otherwise a SolveOutcome.
 */
export function solve(a: Matrix, b: number[], roundPlaces: number): { error: string } | SolveOutcome {
  const m = rowsOf(a)
  const n = colsOf(a)
  if (b.length !== m) return { error: `b has ${b.length} entries; expected ${m} (one per row of A)` }
  const aug: Matrix = a.map((row, i) => [...row, b[i] ?? 0])
  // forward elimination with partial pivoting, tracking pivot columns
  const pivotCols: number[] = []
  let pivotRow = 0
  for (let col = 0; col < n && pivotRow < m; col++) {
    let bestRow = pivotRow
    let best = Math.abs(aug[pivotRow]?.[col] ?? 0)
    for (let r = pivotRow + 1; r < m; r++) {
      const mag = Math.abs(aug[r]?.[col] ?? 0)
      if (mag > best) {
        best = mag
        bestRow = r
      }
    }
    if (best < 1e-12) continue // free column
    if (bestRow !== pivotRow) {
      const tmp = aug[bestRow]!
      aug[bestRow] = aug[pivotRow]!
      aug[pivotRow] = tmp!
    }
    const pivot = aug[pivotRow]?.[col] ?? 1
    for (let c = col; c <= n; c++) aug[pivotRow]![c] = (aug[pivotRow]?.[c] ?? 0) / pivot
    for (let r = pivotRow + 1; r < m; r++) {
      const factor = aug[r]?.[col] ?? 0
      if (factor === 0) continue
      for (let c = col; c <= n; c++) {
        aug[r]![c] = (aug[r]?.[c] ?? 0) - factor * (aug[pivotRow]?.[c] ?? 0)
      }
    }
    pivotCols.push(col)
    pivotRow++
  }
  const rank = pivotCols.length
  // consistency check: a row of all-zero coefficients with nonzero constant
  for (let r = rank; r < m; r++) {
    let allZero = true
    for (let c = 0; c < n; c++) {
      if (Math.abs(aug[r]?.[c] ?? 0) >= 1e-12) {
        allZero = false
        break
      }
    }
    if (allZero && Math.abs(aug[r]?.[n] ?? 0) >= 1e-12) {
      return { kind: 'none', message: `inconsistent system: row ${r} reduces to 0 = ${aug[r]?.[n]} (no solution exists)` }
    }
  }
  if (rank === n) {
    // back substitution on the first `rank` rows (raw doubles, cleaned at the end)
    const solution: number[] = Array.from({ length: n }, () => 0)
    for (let i = rank - 1; i >= 0; i--) {
      const col = pivotCols[i] ?? i
      let sum = aug[i]?.[n] ?? 0
      for (let c = col + 1; c < n; c++) sum -= (aug[i]?.[c] ?? 0) * (solution[c] ?? 0)
      solution[col] = sum / (aug[i]?.[col] ?? 1)
    }
    return { kind: 'unique', solution: cleanMatrix([solution], roundPlaces)[0] }
  }
  // infinite: compute RREF of the augmented matrix, particular + nullspace basis
  const reduced = rref(aug, roundPlaces)
  const freeCols: number[] = []
  for (let c = 0; c < n; c++) {
    if (!pivotCols.includes(c)) freeCols.push(c)
  }
  const particular: number[] = Array.from({ length: n }, () => 0)
  for (let i = 0; i < rank; i++) {
    const col = pivotCols[i] ?? 0
    particular[col] = reduced[i]?.[n] ?? 0
  }
  const basis: Matrix = []
  for (const freeCol of freeCols) {
    const vec: number[] = Array.from({ length: n }, () => 0)
    vec[freeCol] = 1
    for (let i = 0; i < rank; i++) {
      const col = pivotCols[i] ?? 0
      vec[col] = -(reduced[i]?.[freeCol] ?? 0)
    }
    basis.push(cleanMatrix([vec], roundPlaces)[0] ?? [])
  }
  const message = `system has ${rank} pivot(s) and ${freeCols.length} free variable(s); ` +
    'general solution = particular solution + any linear combination of the nullspace basis vectors'
  return { kind: 'infinite', particular, nullspaceBasis: basis, freeVariableCount: freeCols.length, rref: reduced, message }
}

/** Spectrum of a real symmetric matrix, as produced by {@link eigenSymmetric}. */
export interface EigenOutcome {
  /** Eigenvalues in descending order. */
  eigenvalues: number[]
  /** Eigenvectors as ROWS in the same order (row i belongs to eigenvalue i), each unit length. */
  eigenvectors: Matrix
  /** Number of Jacobi rotations applied. */
  rotations: number
  /** Largest |A·v − λ·v| entry over all eigenpairs (honest accuracy report). */
  maxResidual: number
  /** Sum of the eigenvalues — equals the trace, kept as a self-check. */
  traceSum: number
}

/**
 * Eigen-decomposition of a real symmetric matrix via the cyclic Jacobi method.
 *
 * Returns { error } when the matrix is not square, is not symmetric within
 * tolerance, or fails to converge — it never fabricates a spectrum.
 * `roundPlaces` only affects the reported numbers; the iteration itself runs
 * in full double precision.
 */
export function eigenSymmetric(m: Matrix, roundPlaces: number): { error: string } | EigenOutcome {
  const n = rowsOf(m)
  if (n !== colsOf(m)) return { error: `eigen-decomposition requires a square matrix; got ${n}x${colsOf(m)}` }
  let scale = 0
  for (const row of m) for (const v of row) scale = Math.max(scale, Math.abs(v))
  const symTol = 1e-9 * (1 + scale)
  for (let i = 0; i < n; i++) {
    for (let j = i + 1; j < n; j++) {
      const diff = Math.abs((m[i]?.[j] ?? 0) - (m[j]?.[i] ?? 0))
      if (diff > symTol) {
        return {
          error: `matrix is not symmetric: (${i},${j}) = ${m[i]?.[j]} but (${j},${i}) = ${m[j]?.[i]}, difference ${diff} exceeds tolerance ${symTol}; only real symmetric matrices have a guaranteed real spectrum here`,
        }
      }
    }
  }
  const a: Matrix = m.map((row) => [...row])
  const v: Matrix = Array.from({ length: n }, (_, i) => Array.from({ length: n }, (_, j) => (i === j ? 1 : 0)))
  // symmetrise rounding-level asymmetries so every rotation stays exact
  for (let i = 0; i < n; i++) {
    for (let j = i + 1; j < n; j++) {
      const avg = ((a[i]?.[j] ?? 0) + (a[j]?.[i] ?? 0)) / 2
      a[i]![j] = avg
      a[j]![i] = avg
    }
  }
  let frobenius = 0
  for (const row of a) for (const x of row) frobenius += x * x
  const tol = 1e-13 * (1 + Math.sqrt(frobenius))
  const maxSweeps = 100
  let rotations = 0
  let converged = false
  const offDiagonal = (): number => {
    let off = 0
    for (let p = 0; p < n; p++) for (let q = p + 1; q < n; q++) off += (a[p]?.[q] ?? 0) ** 2
    return Math.sqrt(off)
  }
  for (let sweep = 0; sweep < maxSweeps; sweep++) {
    if (offDiagonal() <= tol) {
      converged = true
      break
    }
    for (let p = 0; p < n; p++) {
      for (let q = p + 1; q < n; q++) {
        const apq = a[p]?.[q] ?? 0
        if (Math.abs(apq) <= tol / (n === 0 ? 1 : n)) continue
        const theta = ((a[q]?.[q] ?? 0) - (a[p]?.[p] ?? 0)) / (2 * apq)
        const t = theta === 0 ? 1 : Math.sign(theta) / (Math.abs(theta) + Math.sqrt(theta * theta + 1))
        const c = 1 / Math.sqrt(t * t + 1)
        const s = t * c
        for (let k = 0; k < n; k++) {
          const akp = a[k]?.[p] ?? 0
          const akq = a[k]?.[q] ?? 0
          a[k]![p] = c * akp - s * akq
          a[k]![q] = s * akp + c * akq
        }
        for (let k = 0; k < n; k++) {
          const apk = a[p]?.[k] ?? 0
          const aqk = a[q]?.[k] ?? 0
          a[p]![k] = c * apk - s * aqk
          a[q]![k] = s * apk + c * aqk
        }
        for (let k = 0; k < n; k++) {
          const vkp = v[k]?.[p] ?? 0
          const vkq = v[k]?.[q] ?? 0
          v[k]![p] = c * vkp - s * vkq
          v[k]![q] = s * vkp + c * vkq
        }
        rotations++
      }
    }
  }
  if (!converged && offDiagonal() > tol) {
    return {
      error: `Jacobi iteration did not converge within ${maxSweeps} sweeps (${rotations} rotations, off-diagonal norm ${offDiagonal()}); no spectrum reported rather than an inaccurate one`,
    }
  }
  const order = Array.from({ length: n }, (_, i) => i).sort((i, j) => (a[j]?.[j] ?? 0) - (a[i]?.[i] ?? 0))
  const rawEigenvalues: number[] = []
  const eigenvalues: number[] = []
  const eigenvectors: Matrix = []
  for (const index of order) {
    const lambda = a[index]?.[index] ?? 0
    let column = v.map((row) => row[index] ?? 0)
    let norm2 = 0
    for (const x of column) norm2 += x * x
    const length = Math.sqrt(norm2)
    if (length > 0) column = column.map((x) => x / length)
    // Deterministic sign: the leading non-negligible component is positive.
    // (A largest-magnitude rule would flip unpredictably when two components
    // tie in absolute value up to floating-point dust.)
    let lead = 0
    while (lead < column.length && Math.abs(column[lead] ?? 0) <= 1e-8) lead++
    if (lead < column.length && (column[lead] ?? 0) < 0) column = column.map((x) => -x)
    rawEigenvalues.push(lambda)
    eigenvalues.push(cleanValue(lambda, roundPlaces))
    eigenvectors.push(column.map((x) => cleanValue(x, roundPlaces)))
  }
  let maxResidual = 0
  for (let i = 0; i < n; i++) {
    const vec = eigenvectors[i] ?? []
    const lambda = rawEigenvalues[i] ?? 0
    for (let r = 0; r < n; r++) {
      let sum = 0
      for (let c = 0; c < n; c++) sum += (m[r]?.[c] ?? 0) * (vec[c] ?? 0)
      maxResidual = Math.max(maxResidual, Math.abs(sum - lambda * (vec[r] ?? 0)))
    }
  }
  let traceSum = 0
  for (const lambda of rawEigenvalues) traceSum += lambda
  return {
    eigenvalues,
    eigenvectors,
    rotations,
    maxResidual: cleanValue(maxResidual, roundPlaces),
    traceSum: cleanValue(traceSum, roundPlaces),
  }
}

/** Outcome of an LU factorization with partial pivoting: P·A = L·U. */
export interface LuOutcome {
  /** Row order of the permutation: row i of P·A is row p[i] of A. */
  p: number[]
  /** Unit lower triangular factor (unit diagonal). */
  l: Matrix
  /** Upper triangular factor. */
  u: Matrix
  /** Number of row swaps performed. */
  swaps: number
  /** +1 when the swap count is even, −1 otherwise (sign of the determinant). */
  sign: number
  /** True when some pivot column was numerically zero — the matrix is singular. */
  singular: boolean
  /** sign × product of the U diagonal (self-check against {@link determinant}). */
  determinant: number
  /** max |P·A − L·U| over every entry (raw doubles, then rounded once). */
  residual: number
}

/**
 * LU factorization with partial pivoting: P·A = L·U, L unit lower triangular,
 * U upper triangular. Singular matrices are still factored — zero pivot columns
 * are left untouched (factors stay 0) and reported through `singular`, so callers
 * never receive a silently wrong factor pair.
 */
export function luDecompose(m: Matrix, roundPlaces: number): LuOutcome | { error: string } {
  const n = rowsOf(m)
  if (n !== colsOf(m)) return { error: `LU decomposition requires a square matrix; got ${n}x${colsOf(m)}` }
  const a: Matrix = m.map((row) => [...row])
  const p = Array.from({ length: n }, (_, i) => i)
  const l: Matrix = Array.from({ length: n }, (_, i) => Array.from({ length: n }, (_, j) => (i === j ? 1 : 0)))
  let swaps = 0
  let singular = false
  for (let col = 0; col < n; col++) {
    let pivotRow = col
    let best = Math.abs(a[col]?.[col] ?? 0)
    for (let r = col + 1; r < n; r++) {
      const mag = Math.abs(a[r]?.[col] ?? 0)
      if (mag > best) {
        best = mag
        pivotRow = r
      }
    }
    if (best < 1e-12) {
      // The whole remaining column is zero: nothing to eliminate, the matrix is
      // singular, and the (zero) pivot stays where it is.
      singular = true
      continue
    }
    if (pivotRow !== col) {
      const tmpRow = a[pivotRow]!
      a[pivotRow] = a[col]!
      a[col] = tmpRow
      const tmpIndex = p[pivotRow]!
      p[pivotRow] = p[col]!
      p[col] = tmpIndex
      // multipliers already computed for these two rows belong to the rows now
      for (let j = 0; j < col; j++) {
        const tmp = l[pivotRow]![j]!
        l[pivotRow]![j] = l[col]![j]!
        l[col]![j] = tmp
      }
      swaps++
    }
    const pivot = a[col]?.[col] ?? 0
    for (let r = col + 1; r < n; r++) {
      const factor = (a[r]?.[col] ?? 0) / pivot
      if (factor === 0) continue
      l[r]![col] = factor
      for (let c = col; c < n; c++) a[r]![c] = (a[r]?.[c] ?? 0) - factor * (a[col]?.[c] ?? 0)
    }
  }
  let residual = 0
  for (let i = 0; i < n; i++) {
    for (let j = 0; j < n; j++) {
      let sum = 0
      for (let k = 0; k < n; k++) sum += (l[i]?.[k] ?? 0) * (a[k]?.[j] ?? 0)
      residual = Math.max(residual, Math.abs(sum - (m[p[i]!]?.[j] ?? 0)))
    }
  }
  const sign = swaps % 2 === 0 ? 1 : -1
  let detFromU = sign
  for (let i = 0; i < n; i++) detFromU *= a[i]?.[i] ?? 0
  return {
    p,
    l: cleanMatrix(l, roundPlaces),
    u: cleanMatrix(a, roundPlaces),
    swaps,
    sign,
    singular,
    determinant: cleanValue(detFromU, roundPlaces),
    residual: cleanValue(residual, roundPlaces),
  }
}

/** Raw (unrounded) thin QR factors: A = Q·R, Q m×n orthonormal columns, R n×n upper triangular. */
interface QrFactors {
  q: Matrix
  r: Matrix
}

/**
 * Thin QR via modified Gram–Schmidt with a positive diagonal R. The sign
 * convention makes the factorization unique for full-column-rank input, so
 * independent implementations can be compared entry by entry.
 * Returns { error } when the columns are linearly dependent (QR without column
 * pivoting cannot be completed) — it never invents an orthonormal completion.
 */
function qrFactors(m: Matrix): QrFactors | { error: string } {
  const rows = rowsOf(m)
  const cols = colsOf(m)
  const q: Matrix = Array.from({ length: rows }, () => Array.from({ length: cols }, () => 0))
  const r: Matrix = Array.from({ length: cols }, () => Array.from({ length: cols }, () => 0))
  for (let j = 0; j < cols; j++) {
    const v: number[] = []
    for (let i = 0; i < rows; i++) v.push(m[i]?.[j] ?? 0)
    for (let k = 0; k < j; k++) {
      let dot = 0
      for (let i = 0; i < rows; i++) dot += (q[i]?.[k] ?? 0) * (v[i] ?? 0)
      r[k]![j] = dot
      for (let i = 0; i < rows; i++) v[i] = (v[i] ?? 0) - dot * (q[i]?.[k] ?? 0)
    }
    let squared = 0
    for (const x of v) squared += x * x
    const norm = Math.sqrt(squared)
    r[j]![j] = norm
    if (!(norm > 1e-12)) {
      return {
        error: `columns are linearly dependent: column ${j + 1} lies in the span of the previous ones (rank below ${cols}), so QR without column pivoting cannot be completed`,
      }
    }
    for (let i = 0; i < rows; i++) q[i]![j] = (v[i] ?? 0) / norm
  }
  return { q, r }
}

export interface QrOutcome {
  /** Thin Q (m×n): its columns are orthonormal. */
  q: Matrix
  /** Upper triangular R (n×n) with a positive diagonal. */
  r: Matrix
  /** max |A − Q·R| over every entry. */
  residual: number
  /** max |QᵀQ − I| over every entry (how orthogonal Q really is). */
  orthogonality: number
}

/** Thin QR decomposition of an m×n matrix with m ≥ n; A = Q·R. */
export function qrDecompose(m: Matrix, roundPlaces: number): QrOutcome | { error: string } {
  const rows = rowsOf(m)
  const cols = colsOf(m)
  if (rows < cols) {
    return { error: `QR decomposition requires at least as many rows as columns; got ${rows}x${cols} (use least_squares only for tall systems, and rref/rank here)` }
  }
  const factors = qrFactors(m)
  if ('error' in factors) return { error: factors.error }
  const { q, r } = factors
  let residual = 0
  for (let i = 0; i < rows; i++) {
    for (let j = 0; j < cols; j++) {
      let sum = 0
      for (let k = 0; k < cols; k++) sum += (q[i]?.[k] ?? 0) * (r[k]?.[j] ?? 0)
      residual = Math.max(residual, Math.abs(sum - (m[i]?.[j] ?? 0)))
    }
  }
  let orthogonality = 0
  for (let a = 0; a < cols; a++) {
    for (let b = 0; b < cols; b++) {
      let dot = 0
      for (let i = 0; i < rows; i++) dot += (q[i]?.[a] ?? 0) * (q[i]?.[b] ?? 0)
      orthogonality = Math.max(orthogonality, Math.abs(dot - (a === b ? 1 : 0)))
    }
  }
  return {
    q: cleanMatrix(q, roundPlaces),
    r: cleanMatrix(r, roundPlaces),
    residual: cleanValue(residual, roundPlaces),
    orthogonality: cleanValue(orthogonality, roundPlaces),
  }
}

export interface CholeskyOutcome {
  /** Lower triangular factor with a positive diagonal. */
  l: Matrix
  /** det(A) from the factor: (∏ L_ii)². */
  determinant: number
  /** max |A − L·Lᵀ| over every entry. */
  residual: number
}

/**
 * Cholesky factorization A = L·Lᵀ for a symmetric positive definite matrix.
 * Asymmetric input, or a non-positive pivot at step k, is reported as an error
 * naming the entry / pivot — never as a partial factor.
 */
export function choleskyDecompose(m: Matrix, roundPlaces: number): CholeskyOutcome | { error: string } {
  const n = rowsOf(m)
  if (n !== colsOf(m)) return { error: `Cholesky decomposition requires a square matrix; got ${n}x${colsOf(m)}` }
  let scale = 0
  for (const row of m) for (const v of row) scale = Math.max(scale, Math.abs(v))
  const symTol = 1e-9 * (1 + scale)
  for (let i = 0; i < n; i++) {
    for (let j = i + 1; j < n; j++) {
      const diff = Math.abs((m[i]?.[j] ?? 0) - (m[j]?.[i] ?? 0))
      if (diff > symTol) {
        return {
          error: `Cholesky decomposition requires a symmetric matrix: (${i},${j}) = ${m[i]?.[j]} but (${j},${i}) = ${m[j]?.[i]}, difference ${diff} exceeds tolerance ${symTol}`,
        }
      }
    }
  }
  const l: Matrix = Array.from({ length: n }, () => Array.from({ length: n }, () => 0))
  for (let j = 0; j < n; j++) {
    let diagonal = m[j]?.[j] ?? 0
    for (let k = 0; k < j; k++) diagonal -= (l[j]?.[k] ?? 0) ** 2
    if (!(diagonal > 1e-12)) {
      return {
        error: `matrix is not positive definite: pivot ${j + 1} is ${cleanValue(diagonal, roundPlaces)} (must be > 0 for a Cholesky factorization)`,
      }
    }
    const ljj = Math.sqrt(diagonal)
    l[j]![j] = ljj
    for (let i = j + 1; i < n; i++) {
      let sum = m[i]?.[j] ?? 0
      for (let k = 0; k < j; k++) sum -= (l[i]?.[k] ?? 0) * (l[j]?.[k] ?? 0)
      l[i]![j] = sum / ljj
    }
  }
  let residual = 0
  for (let i = 0; i < n; i++) {
    for (let j = 0; j < n; j++) {
      let sum = 0
      for (let k = 0; k < n; k++) sum += (l[i]?.[k] ?? 0) * (l[j]?.[k] ?? 0)
      residual = Math.max(residual, Math.abs(sum - (m[i]?.[j] ?? 0)))
    }
  }
  let detFromL = 1
  for (let i = 0; i < n; i++) detFromL *= l[i]?.[i] ?? 0
  return {
    l: cleanMatrix(l, roundPlaces),
    determinant: cleanValue(detFromL * detFromL, roundPlaces),
    residual: cleanValue(residual, roundPlaces),
  }
}

export interface LeastSquaresOutcome {
  /** The minimizer of ||A·x − b||. */
  solution: number[]
  /** The minimum itself: ||A·x − b||. */
  residualNorm: number
  /** max |Aᵀ(A·x − b)| — zero (to tolerance) proves x really is the minimizer. */
  normalEquationsResidual: number
  /** Number of columns (all of them are independent when no error is returned). */
  columns: number
  /** Number of rows. */
  rows: number
}

/**
 * Least-squares solution of a tall system (m ≥ n) via the thin QR
 * factorization: x = R⁻¹·Qᵀ·b. Rank-deficient input is reported as an error —
 * the minimizer is then not unique and is not guessed.
 */
export function leastSquares(a: Matrix, b: number[], roundPlaces: number): LeastSquaresOutcome | { error: string } {
  const rows = rowsOf(a)
  const cols = colsOf(a)
  if (b.length !== rows) return { error: `b has ${b.length} entries; expected ${rows} (one per row of A)` }
  if (rows < cols) {
    return { error: `least squares needs at least as many rows as columns; got ${rows}x${cols} (underdetermined: infinitely many exact solutions, none of them is "the" least-squares solution)` }
  }
  const factors = qrFactors(a)
  if ('error' in factors) {
    const rank = rankOf(a, roundPlaces)
    return { error: `A has rank ${rank} of ${cols} columns (${factors.error}); the least-squares solution is not unique, so none is reported` }
  }
  const { q, r } = factors
  const projected = Array.from({ length: cols }, (_, j) => {
    let sum = 0
    for (let i = 0; i < rows; i++) sum += (q[i]?.[j] ?? 0) * (b[i] ?? 0)
    return sum
  })
  const solution = Array.from({ length: cols }, () => 0)
  for (let i = cols - 1; i >= 0; i--) {
    let sum = projected[i] ?? 0
    for (let j = i + 1; j < cols; j++) sum -= (r[i]?.[j] ?? 0) * (solution[j] ?? 0)
    solution[i] = sum / (r[i]?.[i] ?? 1)
  }
  const residualVector = Array.from({ length: rows }, (_, i) => {
    let sum = 0
    for (let j = 0; j < cols; j++) sum += (a[i]?.[j] ?? 0) * (solution[j] ?? 0)
    return sum - (b[i] ?? 0)
  })
  let squared = 0
  for (const value of residualVector) squared += value * value
  let normalResidual = 0
  for (let j = 0; j < cols; j++) {
    let dot = 0
    for (let i = 0; i < rows; i++) dot += (a[i]?.[j] ?? 0) * (residualVector[i] ?? 0)
    normalResidual = Math.max(normalResidual, Math.abs(dot))
  }
  return {
    solution: cleanMatrix([solution], roundPlaces)[0] ?? [],
    residualNorm: cleanValue(Math.sqrt(squared), roundPlaces),
    normalEquationsResidual: cleanValue(normalResidual, roundPlaces),
    columns: cols,
    rows,
  }
}

export interface SvdOutcome {
  /** Number of rows of the input. */
  rows: number
  /** Number of columns of the input. */
  columns: number
  /** Every singular value, descending (one per column of the input). */
  singularValues: number[]
  /** How many singular values exceed the rank tolerance. */
  rank: number
  /** True when rank < min(rows, columns). */
  singular: boolean
  /** Left singular vectors of the non-zero singular values, as COLUMNS (rows × rank). */
  u: Matrix
  /** Right singular vectors of the non-zero singular values, as COLUMNS (columns × rank). */
  v: Matrix
  /** max |A − U·Σ·Vᵀ| over the retained rank (honest accuracy report). */
  residual: number
  /** max entry of |UᵀU − I| and |VᵀV − I| (should be ~0). */
  orthogonality: number
  /** Sweeps of the one-sided Jacobi iteration actually performed. */
  sweeps: number
  /** Column-pair rotations applied. */
  rotations: number
  /** σ₁/σ_rank — present only when the matrix has full rank (a singular matrix has no finite value). */
  conditionNumber?: number
  /** Moore–Penrose pseudo-inverse A⁺ (columns × rows), only when requested. */
  pseudoInverse?: Matrix
  /** max |A·A⁺·A − A| — zero (to tolerance) proves the pseudo-inverse satisfies the defining identity. */
  pseudoInverseResidual?: number
  /** Present when a quantity is deliberately absent (e.g. the condition number of a singular matrix). */
  note?: string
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
export function svdDecompose(m: Matrix, roundPlaces: number, wantPseudoInverse = false): SvdOutcome | { error: string } {
  const rows = rowsOf(m)
  const cols = colsOf(m)
  if (rows === 0 || cols === 0) return { error: 'svd requires a non-empty matrix' }
  let scale = 0
  for (const row of m) for (const x of row) scale = Math.max(scale, Math.abs(x))
  if (scale === 0) {
    // Every singular value is exactly zero: no directions, no condition number.
    return {
      rows,
      columns: cols,
      singularValues: Array.from({ length: cols }, () => 0),
      rank: 0,
      singular: true,
      u: Array.from({ length: rows }, () => [] as number[]),
      v: Array.from({ length: cols }, () => [] as number[]),
      residual: 0,
      orthogonality: 0,
      sweeps: 0,
      rotations: 0,
      note: 'the zero matrix has no non-zero singular values, so there are no singular-vector directions and no condition number',
    }
  }
  const a: Matrix = m.map((row) => [...row])
  const v: Matrix = Array.from({ length: cols }, (_, i) => Array.from({ length: cols }, (_, j) => (i === j ? 1 : 0)))
  const maxSweeps = 60
  const correlation = (p: number, q: number): { alpha: number; beta: number; gamma: number } => {
    let alpha = 0
    let beta = 0
    let gamma = 0
    for (let i = 0; i < rows; i++) {
      const ap = a[i]?.[p] ?? 0
      const aq = a[i]?.[q] ?? 0
      alpha += ap * ap
      beta += aq * aq
      gamma += ap * aq
    }
    return { alpha, beta, gamma }
  }
  const maxRelativeCorrelation = (): number => {
    let worst = 0
    for (let p = 0; p < cols - 1; p++) {
      for (let q = p + 1; q < cols; q++) {
        const { alpha, beta, gamma } = correlation(p, q)
        if (alpha === 0 || beta === 0) continue
        worst = Math.max(worst, Math.abs(gamma) / Math.sqrt(alpha * beta))
      }
    }
    return worst
  }
  let sweeps = 0
  let rotations = 0
  let converged = false
  let remaining = 1
  for (let sweep = 0; sweep < maxSweeps; sweep++) {
    sweeps = sweep + 1
    for (let p = 0; p < cols - 1; p++) {
      for (let q = p + 1; q < cols; q++) {
        const { alpha, beta, gamma } = correlation(p, q)
        if (alpha === 0 || beta === 0) continue
        if (Math.abs(gamma) <= 1e-15 * Math.sqrt(alpha * beta)) continue
        const zeta = (beta - alpha) / (2 * gamma)
        const t = (zeta >= 0 ? 1 : -1) / (Math.abs(zeta) + Math.sqrt(1 + zeta * zeta))
        const c = 1 / Math.sqrt(1 + t * t)
        const s = c * t
        for (let i = 0; i < rows; i++) {
          const ap = a[i]?.[p] ?? 0
          const aq = a[i]?.[q] ?? 0
          a[i]![p] = c * ap - s * aq
          a[i]![q] = s * ap + c * aq
        }
        for (let k = 0; k < cols; k++) {
          const vp = v[k]?.[p] ?? 0
          const vq = v[k]?.[q] ?? 0
          v[k]![p] = c * vp - s * vq
          v[k]![q] = s * vp + c * vq
        }
        rotations++
      }
    }
    // Convergence is measured on the resulting columns, not on "did we rotate":
    // the threshold below is the same one the rotations use, so this is the
    // actual state of the answer rather than a proxy for it.
    remaining = maxRelativeCorrelation()
    if (remaining <= 1e-15) {
      converged = true
      break
    }
  }
  if (!converged) {
    return {
      error: `one-sided Jacobi iteration did not converge within ${maxSweeps} sweeps (${rotations} rotations, largest remaining relative column correlation ${remaining}); no factorization is reported rather than an inaccurate one`,
    }
  }
  const norms = Array.from({ length: cols }, (_, j) => {
    let squared = 0
    for (let i = 0; i < rows; i++) {
      const x = a[i]?.[j] ?? 0
      squared += x * x
    }
    return Math.sqrt(squared)
  })
  const order = Array.from({ length: cols }, (_, j) => j).sort((left, right) => {
    const diff = (norms[right] ?? 0) - (norms[left] ?? 0)
    return diff !== 0 ? diff : left - right
  })
  const sortedValues = order.map((j) => norms[j] ?? 0)
  const largest = sortedValues[0] ?? 0
  const rankTolerance = Math.max(rows, cols) * Number.EPSILON * largest
  const rank = sortedValues.filter((value) => value > rankTolerance).length
  const u: Matrix = Array.from({ length: rows }, () => [] as number[])
  const vThin: Matrix = Array.from({ length: cols }, () => [] as number[])
  const kept: number[] = []
  for (let t = 0; t < rank; t++) {
    const j = order[t] as number
    const norm = sortedValues[t] as number
    let left = Array.from({ length: rows }, (_, i) => (a[i]?.[j] ?? 0) / norm)
    let right = Array.from({ length: cols }, (_, k) => v[k]?.[j] ?? 0)
    // Deterministic sign: the leading non-negligible component of the right
    // singular vector is positive, and the left vector flips with it so that
    // A = U·Σ·Vᵀ is unchanged.
    let lead = 0
    while (lead < cols && Math.abs(right[lead] ?? 0) <= 1e-8) lead++
    if (lead < cols && (right[lead] ?? 0) < 0) {
      right = right.map((x) => -x)
      left = left.map((x) => -x)
    }
    for (let i = 0; i < rows; i++) u[i]!.push(left[i] ?? 0)
    for (let k = 0; k < cols; k++) vThin[k]!.push(right[k] ?? 0)
    kept.push(norm)
  }
  let residual = 0
  for (let i = 0; i < rows; i++) {
    for (let j = 0; j < cols; j++) {
      let sum = 0
      for (let t = 0; t < kept.length; t++) sum += (u[i]?.[t] ?? 0) * (kept[t] as number) * (vThin[j]?.[t] ?? 0)
      residual = Math.max(residual, Math.abs((m[i]?.[j] ?? 0) - sum))
    }
  }
  let orthogonality = 0
  const gramDeviation = (columns: Matrix, count: number): number => {
    let worst = 0
    for (let first = 0; first < count; first++) {
      for (let second = 0; second < count; second++) {
        let dot = 0
        for (let i = 0; i < columns.length; i++) dot += (columns[i]?.[first] ?? 0) * (columns[i]?.[second] ?? 0)
        worst = Math.max(worst, Math.abs(dot - (first === second ? 1 : 0)))
      }
    }
    return worst
  }
  orthogonality = Math.max(gramDeviation(u, kept.length), gramDeviation(vThin, kept.length))
  const outcome: SvdOutcome = {
    rows,
    columns: cols,
    singularValues: sortedValues.map((value) => cleanValue(value, roundPlaces)),
    rank,
    singular: rank < Math.min(rows, cols),
    u: cleanMatrix(u, roundPlaces),
    v: cleanMatrix(vThin, roundPlaces),
    residual: cleanValue(residual, roundPlaces),
    orthogonality: cleanValue(orthogonality, roundPlaces),
    sweeps,
    rotations,
  }
  if (outcome.singular) {
    outcome.note = `rank ${rank} of ${Math.min(rows, cols)}: the smallest singular value is at or below the rank tolerance ${rankTolerance}, so no condition number is reported (it would be infinite) and the factors span only the ${rank} non-negligible direction(s)`
  } else {
    const smallest = kept[kept.length - 1] as number
    outcome.conditionNumber = cleanValue(largest / smallest, roundPlaces)
  }
  if (wantPseudoInverse) {
    // A⁺ = V·Σ⁺·Uᵀ, with 1/σ for every retained singular value.
    const pseudo: Matrix = Array.from({ length: cols }, () => Array.from({ length: rows }, () => 0))
    for (let k = 0; k < cols; k++) {
      for (let i = 0; i < rows; i++) {
        let sum = 0
        for (let t = 0; t < kept.length; t++) sum += (vThin[k]?.[t] ?? 0) / (kept[t] as number) * (u[i]?.[t] ?? 0)
        pseudo[k]![i] = sum
      }
    }
    // Verify the defining identity A·A⁺·A = A with the computed (unrounded) factors.
    const aa = Array.from({ length: rows }, (_, i) =>
      Array.from({ length: rows }, (_, l) => {
        let sum = 0
        for (let k = 0; k < cols; k++) sum += (m[i]?.[k] ?? 0) * (pseudo[k]?.[l] ?? 0)
        return sum
      }))
    let pseudoResidual = 0
    for (let i = 0; i < rows; i++) {
      for (let j = 0; j < cols; j++) {
        let sum = 0
        for (let l = 0; l < rows; l++) sum += (aa[i]?.[l] ?? 0) * (m[l]?.[j] ?? 0)
        pseudoResidual = Math.max(pseudoResidual, Math.abs((m[i]?.[j] ?? 0) - sum))
      }
    }
    outcome.pseudoInverse = cleanMatrix(pseudo, roundPlaces)
    outcome.pseudoInverseResidual = cleanValue(pseudoResidual, roundPlaces)
  }
  return outcome
}

/** Outcome of the four-fundamental-subspaces description of a matrix. */
export interface SubspacesOutcome {
  rows: number
  columns: number
  /** Pivot count of the row-reduced form (numerical rank at the pivot tolerance). */
  rank: number
  /** dim N(A) = columns − rank. */
  nullity: number
  /** dim N(Aᵀ) = rows − rank. */
  leftNullity: number
  /** 1-based column indices that carry a pivot (the independent columns of A). */
  pivotColumns: number[]
  /** Basis of C(A): the pivot columns of A itself, one vector per row. */
  columnSpace: Matrix
  /** Basis of C(Aᵀ) = R(A): the non-zero rows of the reduced form, one vector per row. */
  rowSpace: Matrix
  /** Basis of N(A): one vector per free column, that free entry set to 1. */
  nullSpace: Matrix
  /** Basis of N(Aᵀ), the left null space: vectors w with wᵀ·A = 0, one per row. */
  leftNullSpace: Matrix
  /** max |A·v| over the null-space basis (unrounded basis; ~0 proves A·v = 0). */
  maxAbsANull: number
  /** max |Aᵀ·w| over the left-null-space basis (~0 proves wᵀ·A = 0). */
  maxAbsAtLeftNull: number
  /** Pivot tolerance that decides "numerically zero" (same 1e-12 as the other tools). */
  tolerance: number
  /** Present only when the matrix is rank-deficient. */
  note?: string
}

/** Pivot tolerance shared with rref/rank: |pivot| below this counts as zero. */
const SUBSPACE_PIVOT_TOL = 1e-12

/**
 * Reduced row echelon form in full double precision plus the pivot columns.
 * Kept separate from `rref()` (which returns rounded numbers): the subspace
 * bases must be read off the unrounded elimination, otherwise a tiny pivot
 * residue would be printed as a real basis entry.
 */
function rrefWithPivots(m: Matrix, cols: number): { reduced: Matrix; pivotColumns: number[] } {
  const rowCount = rowsOf(m)
  const a: Matrix = m.map((row) => [...row])
  const pivotColumns: number[] = []
  let pivotCol = 0
  for (let pivotRow = 0; pivotRow < rowCount && pivotCol < cols; pivotRow++) {
    let bestRow = pivotRow
    let best = Math.abs(a[pivotRow]?.[pivotCol] ?? 0)
    for (let r = pivotRow + 1; r < rowCount; r++) {
      const mag = Math.abs(a[r]?.[pivotCol] ?? 0)
      if (mag > best) {
        best = mag
        bestRow = r
      }
    }
    if (best <= SUBSPACE_PIVOT_TOL) {
      pivotCol++
      pivotRow-- // no pivot in this column; keep the same row for the next column
      continue
    }
    if (bestRow !== pivotRow) {
      const tmp = a[bestRow] as number[]
      a[bestRow] = a[pivotRow] as number[]
      a[pivotRow] = tmp
    }
    const pivot = a[pivotRow]?.[pivotCol] as number
    for (let c = pivotCol; c < cols; c++) a[pivotRow]![c] = (a[pivotRow]?.[c] ?? 0) / pivot
    for (let r = 0; r < rowCount; r++) {
      if (r === pivotRow) continue
      const factor = a[r]?.[pivotCol] ?? 0
      if (factor === 0) continue
      for (let c = pivotCol; c < cols; c++) a[r]![c] = (a[r]?.[c] ?? 0) - factor * (a[pivotRow]?.[c] ?? 0)
    }
    pivotColumns.push(pivotCol)
    pivotCol++
  }
  return { reduced: a, pivotColumns }
}

/** One null-space vector per free column: free entry 1, pivot entries read off the RREF row. */
function nullspaceFromRref(reduced: Matrix, pivotColumns: number[], dimension: number): Matrix {
  const isPivot = new Set(pivotColumns)
  const basis: Matrix = []
  for (let free = 0; free < dimension; free++) {
    if (isPivot.has(free)) continue
    const v: number[] = Array.from({ length: dimension }, () => 0)
    v[free] = 1
    for (let i = 0; i < pivotColumns.length; i++) v[pivotColumns[i] as number] = -(reduced[i]?.[free] ?? 0)
    basis.push(v)
  }
  return basis
}

/**
 * The four fundamental subspaces of A (m×n): column space, row space, null
 * space and left null space, each with a basis, plus the two measured
 * residuals that make the "these vectors really are in the kernel" claim
 * checkable. Rank comes from the pivot count at tolerance 1e-12, so rank is
 * the *numerical* rank: a difference below the tolerance is treated as zero
 * (see the note on the outcome).
 */
export function subspaces(m: Matrix, roundPlaces: number): { error: string } | SubspacesOutcome {
  const rows = rowsOf(m)
  const cols = colsOf(m)
  if (rows === 0 || cols === 0) return { error: 'matrix_subspaces requires a non-empty matrix' }
  const { reduced, pivotColumns } = rrefWithPivots(m, cols)
  const rank = pivotColumns.length
  const columnSpaceRaw = pivotColumns.map((c) => m.map((row) => row[c] ?? 0))
  const rowSpaceRaw = reduced.slice(0, rank).map((row) => [...row])
  const nullSpaceRaw = nullspaceFromRref(reduced, pivotColumns, cols)
  const transposed = transpose(m)
  const left = rrefWithPivots(transposed, rows)
  const leftNullSpaceRaw = nullspaceFromRref(left.reduced, left.pivotColumns, rows)

  const maxAbsProduct = (matrix: Matrix, vectors: Matrix, inner: number): number => {
    let worst = 0
    for (const v of vectors) {
      for (let i = 0; i < inner; i++) {
        let sum = 0
        for (let j = 0; j < (matrix[0]?.length ?? 0); j++) sum += (matrix[i]?.[j] ?? 0) * (v[j] ?? 0)
        worst = Math.max(worst, Math.abs(sum))
      }
    }
    return worst
  }
  // Residuals use the unrounded basis vectors: they report the elimination's
  // accuracy, not the decimal printing of the answer.
  const maxAbsANull = maxAbsProduct(m, nullSpaceRaw, rows)
  const maxAbsAtLeftNull = maxAbsProduct(transposed, leftNullSpaceRaw, cols)

  const outcome: SubspacesOutcome = {
    rows,
    columns: cols,
    rank,
    nullity: cols - rank,
    leftNullity: rows - rank,
    pivotColumns: pivotColumns.map((c) => c + 1),
    columnSpace: cleanMatrix(columnSpaceRaw, roundPlaces),
    rowSpace: cleanMatrix(rowSpaceRaw, roundPlaces),
    nullSpace: cleanMatrix(nullSpaceRaw, roundPlaces),
    leftNullSpace: cleanMatrix(leftNullSpaceRaw, roundPlaces),
    maxAbsANull: cleanValue(maxAbsANull, roundPlaces),
    maxAbsAtLeftNull: cleanValue(maxAbsAtLeftNull, roundPlaces),
    tolerance: SUBSPACE_PIVOT_TOL,
  }
  if (rank < Math.min(rows, cols)) {
    outcome.note = `rank ${rank} of min(${rows}, ${cols}) at pivot tolerance ${SUBSPACE_PIVOT_TOL}: `
      + `${outcome.nullity} null-space direction(s) and ${outcome.leftNullity} left-null-space direction(s); `
      + 'differences below the tolerance are treated as zero'
  }
  return outcome
}
