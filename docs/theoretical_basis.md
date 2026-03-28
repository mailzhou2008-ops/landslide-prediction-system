# 理论基础 (Theoretical Basis)

## 概述

地质灾害监测预警系统整合了多种先进的数学模型和机器学习算法，实现高精度的时空一体化预测。本文档详细介绍系统所依据的理论基础。

## 1. 时序预测理论

### 1.1 TCN (Temporal Convolutional Network)

TCN是一种基于卷积神经网络的时序建模方法，相比RNN具有以下优势:

- **并行计算**: 卷积操作可完全并行化
- **灵活的感受野**: 通过堆叠空洞卷积层扩展感受野
- **梯度稳定性**: 避免RNN的梯度消失/爆炸问题

#### 空洞因果卷积

TCN使用空洞因果卷积(Dilated Causal Convolution)来捕获长期依赖:

```
F(s) = (x * d f)(s) = Σ x(s - d·i) · f(i)
```

其中:
- `d` 为空洞因子(dilation factor)
- `f` 为滤波器
- `s` 为时间步

#### 残差连接

每个卷积层使用残差连接(Residual Connection)促进梯度流动:

```
output = Activation(x + Conv(x))
```

### 1.2 CFGM (Conformable Fractional Grey Model)

CFGM是基于分数阶微积分的灰色预测模型，适用于非线性、小样本时序数据。

#### 分数阶导数

使用Conformable分数阶导数定义:

```
D^α f(t) = lim(ε→0) [f(t + εt^(1-α)) - f(t)] / ε
```

其中 `α ∈ (0, 1]` 为分数阶阶数。

#### CFGM(1,1)模型

CFGM(1,1)的基本形式:

```
D^α x^(1)(k) + a x^(1)(k) = b
```

其中:
- `x^(1)` 为原始序列的累加生成序列(AGO)
- `a` 为发展系数
- `b` 为灰色作用量

#### 参数估计

使用最小二乘法估计参数:

```
[a, b]^T = (B^T B)^(-1) B^T Y
```

### 1.3 FGM (Fuzzy Grey Model)

FGM引入模糊数学理论处理灰色系统中的不确定性。

#### 模糊数

FGM使用三角模糊数表示不确定性:

```
Ã = (a, b, c)
```

其中:
- `a` 为下界
- `b` 为中值(最可能值)
- `c` 为上界

#### 模糊灰色微分方程

FGM(1,1)的模糊形式:

```
d⊗x^(1)/dt + a⊗x^(1) = b⊗
```

其中 `⊗` 表示模糊运算。

#### α-截集

使用α-截集将模糊数转化为区间数:

```
Ã_α = [a + α(b-a), c - α(c-b)]
```

### 1.4 VBMC (Variational Bayesian Monte Carlo)

VBMC结合变分推断和贝叶斯蒙特卡洛，用于不确定性量化。

#### 变分推断

通过优化变分分布 `q(θ)` 近似后验分布 `p(θ|D)`:

```
KL[q(θ) || p(θ|D)] = ∫ q(θ) log[q(θ)/p(θ|D)] dθ
```

#### 证据下界(ELBO)

最大化ELBO等价于最小化KL散度:

```
ELBO = E_q[log p(D|θ)] - KL[q(θ) || p(θ)]
```

#### 自适应采样

VBMC使用自适应采样策略:
1. 基于当前变分分布选择采样点
2. 评估目标函数
3. 更新变分分布参数
4. 重复直到收敛

## 2. 空间分析理论

### 2.1 克里金插值 (Kriging)

克里金插值是一种基于地质统计学的最优无偏插值方法。

#### 变差函数

变差函数(Variogram)描述空间相关性:

```
γ(h) = 1/2 Var[Z(s) - Z(s+h)]
```

常用变差函数模型:

**球状模型(Spherical)**:
```
γ(h) = {
    c0 + c1[1.5(h/a) - 0.5(h/a)³]  if h ≤ a
    c0 + c1                         if h > a
}
```

**指数模型(Exponential)**:
```
γ(h) = c0 + c1[1 - exp(-h/a)]
```

**高斯模型(Gaussian)**:
```
γ(h) = c0 + c1[1 - exp(-(h/a)²)]
```

其中:
- `c0`: 块金值(Nugget)
- `c0 + c1`: 基台值(Sill)
- `a`: 变程(Range)

#### 普通克里金

普通克里金估计:

```
Ẑ(s0) = Σ λi Z(si)
```

权重 `λi` 通过求解克里金方程组确定:

```
Σ λj γ(si, sj) + μ = γ(si, s0)  ∀i
Σ λi = 1
```

### 2.2 协克里金 (Cokriging)

协克里金利用主变量和辅助变量之间的相关性提高估计精度。

#### 交叉变差函数

定义主变量 `Z1` 和辅助变量 `Z2` 之间的交叉变差函数:

```
γ12(h) = 1/2 Cov[Z1(s) - Z1(s+h), Z2(s) - Z2(s+h)]
```

#### 协同区域化模型

使用线性协同区域化模型:

```
γij(h) = Σ bkij gbk(h)
```

其中 `gbk` 为基础变差函数模型。

#### 协克里金估计

```
Ẑ1(s0) = Σ λ1i Z1(si) + Σ λ2j Z2(sj)
```

### 2.3 空间异常检测

#### Z-Score方法

计算每个点的Z-Score:

```
Z = (x - μ) / σ
```

其中:
- `μ`: 区域平均值
- `σ`: 区域标准差

判断准则:
- `|Z| > 2`: 异常
- `|Z| > 3`: 显著异常

#### 空间聚类

使用DBSCAN算法检测空间聚类:

```
核心点: 邻域内点数 ≥ MinPts
边界点: 在核心点邻域内
噪声点: 非核心点且非边界点
```

## 3. 信息融合理论

### 3.1 D-S证据理论 (Dempster-Shafer Theory)

D-S证据理论是一种处理不确定性和不完全信息的数学框架。

#### 识别框架

识别框架 `Θ` 包含所有互斥的假设:

```
Θ = {H1, H2, ..., Hn}
```

#### 基本概率分配(BPA)

基本概率分配函数 `m: 2^Θ → [0,1]` 满足:

```
m(∅) = 0
Σ m(A) = 1, A ⊆ Θ
```

#### Dempster组合规则

对于两个证据体 `m1` 和 `m2`:

```
m(A) = (1/K) Σ m1(B) m2(C), B∩C=A
```

其中冲突系数:

```
K = Σ m1(B) m2(C), B∩C=∅
```

#### Pignistic概率转换

将BPA转换为概率分布:

```
BetP(A) = Σ |A∩B|/|B| · m(B) / (1 - m(∅))
```

### 3.2 自适应权重融合

基于模型不确定性动态调整集成权重:

```
wi = (1/σi) / Σ(1/σj)
```

其中 `σi` 为模型i的不确定性估计。

## 4. 预警理论

### 4.1 风险等级划分

基于位移值和变化速率划分风险等级:

| 等级 | 位移(mm) | 速率(mm/day) | 加速度(mm/day²) |
|------|----------|--------------|-----------------|
| 安全 | < 10 | < 2 | < 0.1 |
| 注意 | 10-30 | 2-5 | 0.1-0.5 |
| 警告 | 30-50 | 5-10 | 0.5-1.0 |
| 危险 | > 50 | > 10 | > 1.0 |

### 4.2 预警触发条件

综合多指标触发预警:

```
预警 = w1·I(位移>阈值) + w2·I(速率>阈值) + w3·I(加速度>阈值) > θ
```

## 5. 模型集成策略

### 5.1 加权平均集成

```
ŷ = Σ wi · ŷi
```

### 5.2 堆叠集成(Stacking)

使用元学习器组合基模型预测:

```
ŷ_meta = f_meta(ŷ1, ŷ2, ..., ŷn)
```

### 5.3 贝叶斯模型平均(BMA)

```
p(y|D) = Σ p(y|Mk, D) · p(Mk|D)
```

## 6. 性能评估指标

### 6.1 时序预测指标

**MAE (Mean Absolute Error)**:
```
MAE = 1/n Σ |yi - ŷi|
```

**RMSE (Root Mean Square Error)**:
```
RMSE = √(1/n Σ (yi - ŷi)²)
```

**MAPE (Mean Absolute Percentage Error)**:
```
MAPE = 100/n Σ |yi - ŷi| / |yi|
```

**R² (Coefficient of Determination)**:
```
R² = 1 - Σ(yi - ŷi)² / Σ(yi - ȳ)²
```

### 6.2 空间预测指标

**空间误差**:
```
空间误差 = 100/n Σ |zi - ẑi| / |zi|
```

**克里金方差**:
```
σ²_kriging = E[(Z(s0) - Ẑ(s0))²]
```

## 7. 不确定性量化

### 7.1 预测区间

基于不确定性估计构建预测区间:

```
PI = [ŷ - z_(α/2)·σ, ŷ + z_(α/2)·σ]
```

### 7.2 置信度

预测置信度与不确定性成反比:

```
置信度 = 1 / (1 + σ²)
```

## 参考文献

1. Lea, C., et al. (2017). Temporal convolutional networks for action segmentation and detection. CVPR.
2. Khalil, R., et al. (2014). A new definition of fractional derivative. J. Comput. Appl. Math.
3. Deng, J. (1989). Introduction to grey system theory. J. Grey Syst.
4. Matheron, G. (1963). Principles of geostatistics. Econ. Geol.
5. Dempster, A. P. (1967). Upper and lower probabilities induced by a multivalued mapping. Ann. Math. Stat.
6. Shafer, G. (1976). A Mathematical Theory of Evidence. Princeton University Press.
7. Acerbi, L. (2018). Variational Bayesian Monte Carlo. NeurIPS.

---

*文档版本: 1.0*
*最后更新: 2026-03-28*
