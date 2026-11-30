/**
 * Tests for the v0.5.0 `matrix_subspaces` tool: the four fundamental subspaces
 * of a matrix (column space, row space, null space, left null space), their
 * bases, the rank–nullity bookkeeping, and the kernel residuals.
 *
 * ORACLE: test/oracle/anchors.py
 *
 * Every expectation below was produced by `python3 test/oracle/anchors.py`
 * section F, which recomputes all four subspaces in exact `fractions`
 * arithmetic with no pivot tolerance at all — the plugin runs float
 * Gauss–Jordan with a 1e-12 one. Section F prints both answers for the cases
 * where the two can disagree; the comments here say which one applies.
 */

import { describe, expect, it } from 'vitest'
import { subspaces, type Matrix, type SubspacesOutcome } from '../src/matrix.ts'
import { resolveConfig } from '../src/index.ts'
import { buildLinalgTools } from '../src/tools.ts'

const ROUND = 10
const TOLERANCE = 1e-12

type Exec = (args: unknown) => Promise<unknown>

function assertNoUndefined(node: unknown, path = 'root'): void {
  if (node === null) return
  if (Array.isArray(node)) {
    node.forEach((item, i) => assertNoUndefined(item, `${path}[${i}]`))
    return
  }
  if (typeof node === 'object') {
    for (const [key, value] of Object.entries(node as Record<string, unknown>)) {
      expect(value, `${path}.${key} must not be undefined`).not.toBeUndefined()
      assertNoUndefined(value, `${path}.${key}`)
    }
  }
}

/** Narrow the union returned by subspaces(), failing the test on an error. */
function expectSubspaces(m: Matrix): SubspacesOutcome {
  const out = subspaces(m, ROUND)
  if ('error' in out) throw new Error(`unexpected error: ${out.error}`)
  return out
}

function expectVectors(actual: Matrix | undefined, expected: Matrix): void {
  expect(actual).toEqual(expected)
}

describe('four fundamental subspaces — exact anchors from section F', () => {
  it('full-rank 2x2 [[2,1],[1,3]]: every subspace but the whole space is trivial', () => {
    const out = expectSubspaces([[2, 1], [1, 3]])
    expect(out.rows).toBe(2)
    expect(out.columns).toBe(2)
    expect(out.rank).toBe(2)
    expect(out.nullity).toBe(0)
    expect(out.leftNullity).toBe(0)
    expect(out.pivotColumns).toEqual([1, 2])
    // The column space is spanned by the columns of A itself, not by e1/e2.
    expectVectors(out.columnSpace, [[2, 1], [1, 3]])
    expectVectors(out.rowSpace, [[1, 0], [0, 1]])
    expectVectors(out.nullSpace, [])
    expectVectors(out.leftNullSpace, [])
    expect(out.maxAbsANull).toBe(0)
    expect(out.maxAbsAtLeftNull).toBe(0)
    expect(out.note).toBeUndefined()
  })

  it('rank-1 2x3 [[1,2,3],[2,4,6]]: two null directions, one left-null direction', () => {
    const out = expectSubspaces([[1, 2, 3], [2, 4, 6]])
    expect(out.rank).toBe(1)
    expect(out.nullity).toBe(2)
    expect(out.leftNullity).toBe(1)
    expect(out.pivotColumns).toEqual([1])
    expectVectors(out.columnSpace, [[1, 2]])
    expectVectors(out.rowSpace, [[1, 2, 3]])
    // Free columns 2 and 3, each with its own free entry set to 1.
    expectVectors(out.nullSpace, [[-2, 1, 0], [-3, 0, 1]])
    expectVectors(out.leftNullSpace, [[-2, 1]])
    expect(out.maxAbsANull).toBe(0)
    expect(out.maxAbsAtLeftNull).toBe(0)
    expect(out.note).toContain('rank 1 of min(2, 3)')
  })

  it('singular 2x2 [[1,2],[2,4]]: null and left-null space coincide', () => {
    const out = expectSubspaces([[1, 2], [2, 4]])
    expect(out.rank).toBe(1)
    expect(out.nullity).toBe(1)
    expect(out.leftNullity).toBe(1)
    expectVectors(out.columnSpace, [[1, 2]])
    expectVectors(out.rowSpace, [[1, 2]])
    expectVectors(out.nullSpace, [[-2, 1]])
    expectVectors(out.leftNullSpace, [[-2, 1]])
    expect(out.maxAbsANull).toBe(0)
    expect(out.maxAbsAtLeftNull).toBe(0)
  })

  it('3x3 [[1,2,3],[4,5,6],[7,8,9]]: rank 2 with the (1,−2,1) kernel', () => {
    const out = expectSubspaces([[1, 2, 3], [4, 5, 6], [7, 8, 9]])
    expect(out.rank).toBe(2)
    expect(out.nullity).toBe(1)
    expect(out.leftNullity).toBe(1)
    expect(out.pivotColumns).toEqual([1, 2])
    expectVectors(out.columnSpace, [[1, 4, 7], [2, 5, 8]])
    expectVectors(out.rowSpace, [[1, 0, -1], [0, 1, 2]])
    expectVectors(out.nullSpace, [[1, -2, 1]])
    expectVectors(out.leftNullSpace, [[1, -2, 1]])
  })

  it('identity 3: column and row bases are the standard basis', () => {
    const out = expectSubspaces([[1, 0, 0], [0, 1, 0], [0, 0, 1]])
    expect(out.rank).toBe(3)
    expect(out.nullity).toBe(0)
    expect(out.leftNullity).toBe(0)
    expect(out.pivotColumns).toEqual([1, 2, 3])
    expectVectors(out.columnSpace, [[1, 0, 0], [0, 1, 0], [0, 0, 1]])
    expectVectors(out.rowSpace, [[1, 0, 0], [0, 1, 0], [0, 0, 1]])
    expectVectors(out.nullSpace, [])
    expectVectors(out.leftNullSpace, [])
  })

  it('zero 2x3: rank 0, both kernels are the whole space (empty column/row basis)', () => {
    const out = expectSubspaces([[0, 0, 0], [0, 0, 0]])
    expect(out.rank).toBe(0)
    expect(out.nullity).toBe(3)
    expect(out.leftNullity).toBe(2)
    expect(out.pivotColumns).toEqual([])
    // Genuinely empty bases come back as [] rather than a zero vector.
    expectVectors(out.columnSpace, [])
    expectVectors(out.rowSpace, [])
    expectVectors(out.nullSpace, [[1, 0, 0], [0, 1, 0], [0, 0, 1]])
    expectVectors(out.leftNullSpace, [[1, 0], [0, 1]])
    expect(out.maxAbsANull).toBe(0)
    expect(out.maxAbsAtLeftNull).toBe(0)
  })

  it('tall 3x2 [[1,2],[3,4],[5,6]]: full column rank, one left-null direction', () => {
    const out = expectSubspaces([[1, 2], [3, 4], [5, 6]])
    expect(out.rank).toBe(2)
    expect(out.nullity).toBe(0)
    expect(out.leftNullity).toBe(1)
    expectVectors(out.columnSpace, [[1, 3, 5], [2, 4, 6]])
    expectVectors(out.rowSpace, [[1, 0], [0, 1]])
    expectVectors(out.nullSpace, [])
    // Rows 1 and 3 sum to twice row 2, so (1, −2, 1) kills every column.
    expectVectors(out.leftNullSpace, [[1, -2, 1]])
  })

  it('wide 2x3 [[1,2,3],[4,5,6]]: full row rank, one null direction', () => {
    const out = expectSubspaces([[1, 2, 3], [4, 5, 6]])
    expect(out.rank).toBe(2)
    expect(out.nullity).toBe(1)
    expect(out.leftNullity).toBe(0)
    expectVectors(out.columnSpace, [[1, 4], [2, 5]])
    expectVectors(out.rowSpace, [[1, 0, -1], [0, 1, 2]])
    expectVectors(out.nullSpace, [[1, -2, 1]])
    expectVectors(out.leftNullSpace, [])
  })

  it('pivot-skipped 3x3 [[1,2,3],[2,4,7],[3,6,11]]: pivots land in columns 1 and 3', () => {
    const out = expectSubspaces([[1, 2, 3], [2, 4, 7], [3, 6, 11]])
    expect(out.rank).toBe(2)
    expect(out.nullity).toBe(1)
    expect(out.leftNullity).toBe(1)
    // Column 2 is a multiple of column 1, so the second pivot skips to column 3.
    expect(out.pivotColumns).toEqual([1, 3])
    expectVectors(out.columnSpace, [[1, 2, 3], [3, 7, 11]])
    expectVectors(out.rowSpace, [[1, 2, 0], [0, 0, 1]])
    expectVectors(out.nullSpace, [[-2, 1, 0]])
    expectVectors(out.leftNullSpace, [[1, -2, 1]])
  })

  it('fraction_rank1 [[0.5,1],[1,2]]: half-integer entries are exact and rank 1', () => {
    const out = expectSubspaces([[0.5, 1], [1, 2]])
    expect(out.rank).toBe(1)
    expectVectors(out.columnSpace, [[0.5, 1]])
    expectVectors(out.rowSpace, [[1, 2]])
    expectVectors(out.nullSpace, [[-2, 1]])
    expectVectors(out.leftNullSpace, [[-2, 1]])
  })

  it('float_dust [[0.1,0.2],[0.3,0.6]]: the kernel is found despite binary dust', () => {
    // Section F: exact rank 1 in binary rationals, and the exact left-null
    // vector is (−3.0000000000000004, 1) — printed at 10 decimals as (−3, 1).
    const out = expectSubspaces([[0.1, 0.2], [0.3, 0.6]])
    expect(out.rank).toBe(1)
    expect(out.nullity).toBe(1)
    expect(out.leftNullity).toBe(1)
    expectVectors(out.columnSpace, [[0.1, 0.3]])
    expectVectors(out.rowSpace, [[1, 2]])
    expectVectors(out.nullSpace, [[-2, 1]])
    expectVectors(out.leftNullSpace, [[-3, 1]])
    expect(out.maxAbsANull).toBe(0)
    expect(out.maxAbsAtLeftNull).toBe(0)
  })

  it('hilbert_2x2 [[0.5,1/3],[1/3,0.25]]: full rank with awkward entries', () => {
    const out = expectSubspaces([[0.5, 1 / 3], [1 / 3, 0.25]])
    expect(out.rank).toBe(2)
    expect(out.nullity).toBe(0)
    expect(out.leftNullity).toBe(0)
    expectVectors(out.columnSpace, [[0.5, 0.3333333333], [0.3333333333, 0.25]])
    expectVectors(out.rowSpace, [[1, 0], [0, 1]])
    expectVectors(out.nullSpace, [])
    expectVectors(out.leftNullSpace, [])
  })
})

describe('subspace invariants (computed from the output, not hand-typed)', () => {
  const cases: Matrix[] = [
    [[2, 1], [1, 3]],
    [[1, 2, 3], [2, 4, 6]],
    [[1, 2], [2, 4]],
    [[1, 2, 3], [4, 5, 6], [7, 8, 9]],
    [[0, 0, 0], [0, 0, 0]],
    [[1, 2], [3, 4], [5, 6]],
    [[1, 2, 3], [4, 5, 6]],
    [[1, 2, 3], [2, 4, 7], [3, 6, 11]],
    [[0.1, 0.2], [0.3, 0.6]],
    [[2, 0, 1], [0, 3, 0], [1, 0, 2]],
  ]

  it('rank + nullity = columns and rank + leftNullity = rows for every case', () => {
    for (const m of cases) {
      const out = expectSubspaces(m)
      expect(out.rank + out.nullity).toBe(out.columns)
      expect(out.rank + out.leftNullity).toBe(out.rows)
      expect(out.nullSpace.length).toBe(out.nullity)
      expect(out.leftNullSpace.length).toBe(out.leftNullity)
      expect(out.columnSpace.length).toBe(out.rank)
      expect(out.rowSpace.length).toBe(out.rank)
    }
  })

  it('every reported null vector satisfies A·v = 0 and every left-null vector wᵀ·A = 0', () => {
    for (const m of cases) {
      const out = expectSubspaces(m)
      const rows = m.length
      const cols = m[0]!.length
      for (const v of out.nullSpace) {
        expect(v.length).toBe(cols)
        for (let i = 0; i < rows; i++) {
          let sum = 0
          for (let j = 0; j < cols; j++) sum += m[i]![j]! * v[j]!
          expect(Math.abs(sum)).toBeLessThan(1e-9)
        }
      }
      for (const w of out.leftNullSpace) {
        expect(w.length).toBe(rows)
        for (let j = 0; j < cols; j++) {
          let sum = 0
          for (let i = 0; i < rows; i++) sum += w[i]! * m[i]![j]!
          expect(Math.abs(sum)).toBeLessThan(1e-9)
        }
      }
    }
  })

  it('each null-space vector sets exactly one free variable to 1 and zeroes the others', () => {
    for (const m of cases) {
      const out = expectSubspaces(m)
      const cols = m[0]!.length
      const free = Array.from({ length: cols }, (_, i) => i + 1).filter((c) => !out.pivotColumns.includes(c))
      expect(free.length).toBe(out.nullity)
      // Basis vector k belongs to free column k: that entry is 1, every other
      // free entry is 0 — that is the convention the description promises.
      out.nullSpace.forEach((v, k) => {
        free.forEach((column, index) => {
          expect(v[column - 1], `vector ${k}, free column ${column}`).toBe(index === k ? 1 : 0)
        })
      })
    }
  })

  it('pivot columns are 1-based, unique, ascending and inside the matrix', () => {
    for (const m of cases) {
      const out = expectSubspaces(m)
      const cols = m[0]!.length
      expect(out.pivotColumns.length).toBe(out.rank)
      for (let i = 0; i < out.pivotColumns.length; i++) {
        const c = out.pivotColumns[i] as number
        expect(Number.isInteger(c)).toBe(true)
        expect(c).toBeGreaterThanOrEqual(1)
        expect(c).toBeLessThanOrEqual(cols)
        if (i > 0) expect(c).toBeGreaterThan(out.pivotColumns[i - 1] as number)
      }
    }
  })

  it('the rank tolerance is the documented 1e-12 and is reported', () => {
    const out = expectSubspaces([[1, 2], [2, 4]])
    expect(out.tolerance).toBe(TOLERANCE)
  })

  it('is deterministic: the same matrix always gives the same basis', () => {
    const m: Matrix = [[1, 2, 3], [2, 4, 7], [3, 6, 11]]
    expect(expectSubspaces(m)).toEqual(expectSubspaces(m))
  })
})

describe('matrix_subspaces tool', () => {
  const tools = buildLinalgTools(resolveConfig({}))
  const run = tools.matrix_subspaces.execute as unknown as Exec

  it('returns a lossless payload: no undefined keys anywhere', async () => {
    const result = await run({ matrix: [[1, 2, 3], [2, 4, 6]] })
    assertNoUndefined(result)
    expect((result as { valid: boolean }).valid).toBe(true)
  })

  it('omits the note for a full-rank matrix (the absence is the honest answer)', async () => {
    const result = await run({ matrix: [[2, 1], [1, 3]] }) as Record<string, unknown>
    expect('note' in result).toBe(false)
  })

  it('renders rank, every basis and the residuals', async () => {
    const result = await run({ matrix: [[1, 2, 3], [4, 5, 6], [7, 8, 9]] })
    const text = tools.matrix_subspaces.output.render({ matrix: [[1, 2, 3], [4, 5, 6], [7, 8, 9]] }, result)[0]?.text ?? ''
    expect(text).toContain('A is 3x3: rank 2')
    expect(text).toContain('nullity dim N(A) 1')
    expect(text).toContain('left nullity dim N(Aᵀ) 1')
    expect(text).toContain('pivot columns (1-based): 1, 2')
    expect(text).toContain('column space C(A) (dimension 2)')
    expect(text).toContain('[1, -2, 1]')
    expect(text).toContain('max |A·v| over N(A) basis 0')
  })

  it('renders the empty basis of a zero matrix as a dimension-0 statement', async () => {
    const result = await run({ matrix: [[0, 0, 0], [0, 0, 0]] })
    const text = tools.matrix_subspaces.output.render({ matrix: [[0, 0, 0], [0, 0, 0]] }, result)[0]?.text ?? ''
    expect(text).toContain('column space C(A) (dimension 0): (empty basis)')
    expect(text).toContain('pivot columns (1-based): (none: rank 0)')
    expect(text).toContain('null space N(A) (dimension 3)')
  })

  it('renders the rank-deficiency note', async () => {
    const result = await run({ matrix: [[1, 2], [2, 4]] })
    const text = tools.matrix_subspaces.output.render({ matrix: [[1, 2], [2, 4]] }, result)[0]?.text ?? ''
    expect(text).toContain('rank 1 of min(2, 2) at pivot tolerance')
    expect(text).toContain('differences below the tolerance are treated as zero')
  })

  it('rejects ragged input explicitly and lets the schema reject non-finite entries', async () => {
    const ragged = await run({ matrix: [[1, 2], [3]] }) as Record<string, unknown>
    expect(ragged.valid).toBe(false)
    expect(String(ragged.error)).toContain('rectangular')

    // The tool schema is the first gate for non-finite numbers: it rejects the
    // call before execute runs, which is why the message names the argument.
    await expect(run({ matrix: [[1, Number.POSITIVE_INFINITY]] })).rejects.toThrow(/finite/)

    const empty = await run({ matrix: [] }) as Record<string, unknown>
    expect(empty.valid).toBe(false)
    expect(String(empty.error)).toContain('non-empty')
  })

  it('is registered alongside the other eight tools', () => {
    expect(Object.keys(tools).sort()).toEqual([
      'least_squares',
      'matrix_compute',
      'matrix_decompose',
      'matrix_eigen',
      'matrix_multiply',
      'matrix_subspaces',
      'matrix_svd',
      'solve_linear',
      'vector_ops',
    ])
  })
})
