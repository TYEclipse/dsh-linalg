/**
 * Tool definitions for dsh-linalg: nine pure-math tools exposed via defineTool.
 *   matrix_multiply — matrix product A·B with dimension checking
 *   matrix_compute  — transpose / determinant / inverse / trace / rref / rank / power
 *   matrix_decompose— LU / QR / Cholesky factors with measured residuals
 *   matrix_svd      — singular values, rank, condition number, optional pseudo-inverse
 *   matrix_subspaces— the four fundamental subspaces with bases and residuals
 *   matrix_eigen    — symmetric eigen-decomposition with residuals
 *   least_squares   — minimizer of ||A·x − b|| for tall systems
 *   solve_linear    — solve Ax = b with unique / infinite / none classification
 *   vector_ops      — dot / cross / norm / projection / angle
 *
 * @module dsh-linalg/tools
 */
import { type ToolDefinition } from '@deepseek-ai/dsh-tools';
import type { ResolvedConfig } from './index.ts';
export interface ToolSet {
    matrix_multiply: ToolDefinition;
    matrix_compute: ToolDefinition;
    matrix_decompose: ToolDefinition;
    matrix_svd: ToolDefinition;
    matrix_subspaces: ToolDefinition;
    matrix_eigen: ToolDefinition;
    least_squares: ToolDefinition;
    solve_linear: ToolDefinition;
    vector_ops: ToolDefinition;
}
/** Build all four linalg tool definitions. */
export declare function buildLinalgTools(config: ResolvedConfig): ToolSet;
//# sourceMappingURL=tools.d.ts.map