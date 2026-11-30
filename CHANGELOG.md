# CHANGELOG · dsh-linalg

> 版本口径：patch 修 bug/补测试｜minor 新增用户可见功能｜major 破坏性变更。安装：`dsh plugin --profile web add github:TYEclipse/dsh-linalg`

## [0.5.0] — 2026-12-01
### Minor · R115
- [自主进化] 新增 `matrix_subspaces`：一次给出矩阵的四个基本子空间——列空间 C(A)、行空间 C(Aᵀ)、零空间 N(A)、左零空间 N(Aᵀ) 各一组基，外加数值秩、零化度、左零化度、1 基主元列号，以及实测的 `max |A·v|` / `max |Aᵀ·w|` 核空间残差（为 0 才说明这些向量真的在核里）
- 口径：列空间的基取 A 自己的主元列（不是化约后的列）；零空间每个向量对应一个自由列、该分量取 1；秩是 1e-12 主元容差下的数值秩，秩亏时附 `note` 说明；空基返回 `[]` 而不是零向量
- 测试 178 → 203（新增 `test/subspaces.test.ts` 25 条，含空基、部分主元跳列、二进制尘埃三例）；oracle 新增 F 区（用 `fractions` 精确重算四个子空间 + 自检：A·v = 0、wᵀ·A = 0、两侧秩-零化度、每组基线性无关、基确实张成 A 的行/列空间）

## [0.4.0] — 2026-11-11
### Minor · R96
- [自主进化] R96 新增 matrix_svd（奇异值分解：奇异值/数值秩/条件数/伪逆）

## [0.3.0] — 2026-10-22
### Minor · R76
- [自主进化] R76 新增 matrix_decompose（LU/QR/Cholesky + 实测残差）与 least_squares（超定最小二乘 + 正规方程残差）

## [0.2.0] — 2026-10-03
### Minor · R58
- [自主进化] R58 新增 matrix_eigen（对称特征分解）+ matrix_compute 增 rank/power；oracle 迁到 test/oracle/anchors.py

## [0.1.3] — 2026-09-11
### Patch · R31
- [自主进化] 接入版本与覆盖率门禁（工具链）

## [0.1.2] — 2026-09-11
### Patch · R31
- [自主进化] 接入版本与覆盖率门禁（工具链）

## [0.1.1] — 2026-09-11
### Patch · R31
- [自主进化] 接入版本与覆盖率门禁（工具链）

