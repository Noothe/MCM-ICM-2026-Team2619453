\# HTOM-LB 项目模型推导公式与伪代码



\## Model I: Hybrid Transport Optimization (确定性多目标优化)



\### 概述

针对建设期时间-成本优化，使用NSGA-II求解Pareto前沿，引入JIT平滑策略处理现金流。



\### 关键符号

\- \\( M \\): 总运输需求 = 100,000,000 吨

\- \\( M\_e \\): 分配给太空电梯的物资量 (吨)

\- \\( M\_r \\): 分配给火箭的物资量 = \\( M - M\_e \\) (吨)

\- \\( C\_e \\): 电梯年最大运力 = 537,000 吨/年

\- \\( C\_r \\): 火箭年最大运力 = 262,500 吨/年

\- \\( F\_e \\): 电梯固定建设成本 (USD)

\- \\( V\_e \\): 电梯单位变动成本 = 52,000 USD/吨

\- \\( V\_r \\): 火箭单位变动成本 = 125,000 USD/吨

\- \\( r \\): 资金折现率 = 4%

\- \\( T \\): 项目总工期 (年)

\- \\( NPV \\): 项目总成本净现值 (USD)



\### 数学公式

1\. 时间模型（木桶效应）：

&nbsp;  \\\[

&nbsp;  T = \\max\\left( \\frac{M\_e}{C\_e}, \\frac{M\_r}{C\_r} \\right)

&nbsp;  \\]



2\. JIT平滑后的年均运营支出（OPEX）：

&nbsp;  对于电梯（如果 \\( T\_e < T \\)，则平滑）：

&nbsp;  \\\[

&nbsp;  OPEX\_e = V\_e \\cdot \\frac{M\_e}{T}

&nbsp;  \\]

&nbsp;  类似地计算火箭 OPEX\_r。



3\. 净现值目标函数：

&nbsp;  \\\[

&nbsp;  NPV = F\_e + \\sum\_{t=1}^{T} \\frac{OPEX\_e + OPEX\_r}{(1 + r)^t}

&nbsp;  \\]



4\. 优化问题：

&nbsp;  \\\[

&nbsp;  \\min (T, NPV) \\quad s.t. \\quad M\_e + M\_r = M, \\quad 0 \\leq M\_e \\leq M

&nbsp;  \\]



\### 伪代码（NSGA-II 求解）

```python

\# NSGA-II Pseudocode for Pareto Frontier

import random  # Simulate NSGA-II



def evaluate(individual):  # individual = M\_e

&nbsp;   M\_r = M - individual

&nbsp;   T\_e = individual / C\_e

&nbsp;   T\_r = M\_r / C\_r

&nbsp;   T = max(T\_e, T\_r)

&nbsp;   # JIT Smoothing: Adjust OPEX to spread over T years

&nbsp;   OPEX\_e = V\_e \* (individual / T)

&nbsp;   OPEX\_r = V\_r \* (M\_r / T)

&nbsp;   NPV = F\_e

&nbsp;   for t in range(1, int(T) + 1):

&nbsp;       NPV += (OPEX\_e + OPEX\_r) / (1 + r)\*\*t

&nbsp;   return T, NPV  # Objectives: minimize both



\# Population Initialization

population = \[random.uniform(0, M) for \_ in range(150)]  # Pop size 150



\# Evolution Loop (200 generations)

for gen in range(200):

&nbsp;   # Selection, Crossover (SBX), Mutation (PM) - Simulated

&nbsp;   offspring = \[]  # Generate new via operators

&nbsp;   for i in range(len(population) // 2):

&nbsp;       parent1, parent2 = random.sample(population, 2)

&nbsp;       child = (parent1 + parent2) / 2  # Simple crossover sim

&nbsp;       child += random.uniform(-0.1 \* M, 0.1 \* M)  # Mutation sim

&nbsp;       child = max(0, min(M, child))

&nbsp;       offspring.append(child)

&nbsp;   # Evaluate and Non-dominated Sorting

&nbsp;   combined = population + offspring

&nbsp;   fronts = non\_dominated\_sort(combined)  # Implement NSGA-II sorting

&nbsp;   population = crowd\_distance\_select(fronts, 150)  # Select top 150



\# Output Pareto Front

pareto\_front = fronts\[0]  # First front solutions

```



\## Model II: Stochastic Risk Quantification (随机优化与风险评估)



\### 概述

从“Q2模型报告.docx”，扩展确定性模型为随机模型，使用Monte Carlo模拟处理火箭失败和电梯故障。



\### 关键符号

\- \\( \\lambda\_r \\): 火箭发射失败率 = 2%

\- \\( \\lambda\_e \\): 电梯年故障概率 = 0.1% (日基，报告中扩展为年0.1-0.6)

\- \\( D\_e \\): 电梯平均维修时间 = 30 天 (15-90 天范围)

\- \\( O\\\&M\_f \\): 年固定运维成本 (电梯 $265M/year, 火箭 $2B/year)



\### 数学公式

1\. 火箭沉没成本修正：

&nbsp;  \\\[

&nbsp;  M\_r^{effective} = M\_r \\cdot (1 - \\lambda\_r), \\quad Cost\_r = V\_r \\cdot \\frac{M\_r}{1 - \\lambda\_r}

&nbsp;  \\]



2\. 电梯有效运力修正：

&nbsp;  \\\[

&nbsp;  C\_e^{effective} = C\_e \\cdot (1 - \\lambda\_e \\cdot \\frac{D\_e}{365})

&nbsp;  \\]

&nbsp;  额外维修成本： \\( Penalty = O\\\&M\_f \\cdot \\lambda\_e \\)



3\. 随机NPV：

&nbsp;  \\\[

&nbsp;  NPV\_{stoc} = F\_e + \\sum\_{t=1}^{T} \\frac{OPEX\_e(t) + OPEX\_r(t) + Penalty(t)}{(1 + r)^t}

&nbsp;  \\]

&nbsp;  其中 OPEX(t) 为随机变量。



\### 伪代码（向量化Monte Carlo模拟）

```python

import numpy as np



\# Parameters

N\_sim = 500  # Simulations

lambda\_r = 0.02  # Rocket failure

lambda\_e\_range = np.linspace(0.1, 0.6, 50)  # For risk matrix

D\_e\_range = np.linspace(15, 90, 50)



def monte\_carlo(M\_e, M\_r):

&nbsp;   T\_det = max(M\_e / C\_e, M\_r / C\_r)  # Deterministic T

&nbsp;   results = np.zeros((N\_sim, 2))  # \[T, NPV] per sim

&nbsp;   for i in range(N\_sim):

&nbsp;       # Random vars

&nbsp;       fail\_r = np.random.binomial(1, lambda\_r, size=int(M\_r / 150))  # Per launch (150t/load)

&nbsp;       M\_r\_eff = M\_r \* (1 - np.mean(fail\_r))

&nbsp;       C\_e\_eff = C\_e \* (1 - np.random.uniform(0.1, 0.6) \* np.random.uniform(15,90)/365)

&nbsp;       T\_stoc = max(M\_e / C\_e\_eff, M\_r\_eff / C\_r)

&nbsp;       # JIT Smoothing on stochastic T

&nbsp;       OPEX\_e = V\_e \* (M\_e / T\_stoc)

&nbsp;       OPEX\_r = V\_r \* (M\_r\_eff / T\_stoc)

&nbsp;       Penalty = O\_M\_f \* np.random.uniform(0.1, 0.6)  # Random failure

&nbsp;       NPV = F\_e

&nbsp;       for t in range(1, int(T\_stoc) + 1):

&nbsp;           NPV += (OPEX\_e + OPEX\_r + Penalty) / (1 + r)\*\*t

&nbsp;       results\[i] = \[T\_stoc, NPV]

&nbsp;   return np.mean(results, axis=0), np.std(results, axis=0)  # Mean \& Std for risk



\# Risk Matrix Generation

matrix = np.zeros((len(lambda\_e\_range), len(D\_e\_range)))

for i, le in enumerate(lambda\_e\_range):

&nbsp;   for j, de in enumerate(D\_e\_range):

&nbsp;       # Simulate avg NPV for cell

&nbsp;       matrix\[i,j] = monte\_carlo(M\_e\_opt, M\_r\_opt)\[0]\[1]  # NPV mean



\# Output: Probabilities (e.g., P(T < threshold) = 100%)

```



\## Model III: EOQ Optimization for Water Resupply



\### 概述

从“模型报告.docx”，针对运营期水补给，使用EOQ模型优化批量和频率。



\### 关键符号

\- \\( D \\): 年补给需求 = 182,500 吨/年

\- \\( Q \\): 每次补给批量 (吨)

\- \\( \\alpha \\): 电梯使用比例 \[0,1]

\- \\( S \\): 单次订货固定成本 (电梯 ~0, 火箭 $5M)

\- \\( h \\): 单位年持有成本率 = 10%

\- \\( V \\): 加权单位运输成本 = \\( \\alpha V\_e + (1-\\alpha) V\_r \\)



\### 数学公式

1\. 年需求计算：

&nbsp;  \\\[

&nbsp;  D = N \\times 50 \\times 365 \\times (1 - \\eta) \\times 0.001 = 182,500 \\quad (\\eta = 90\\%)

&nbsp;  \\]



2\. 总年度成本：

&nbsp;  \\\[

&nbsp;  TAC(Q, \\alpha) = \\frac{D}{Q} S + D \\cdot V(\\alpha) + \\frac{Q}{2} h

&nbsp;  \\]



3\. 最优批量：

&nbsp;  \\\[

&nbsp;  Q^\* = \\sqrt{\\frac{2 D S}{h}}

&nbsp;  \\]

&nbsp;  周期 \\( T\_c = Q^\* / (D / 365) \\)



\### 伪代码（EOQ求解与敏感性）

```python

import numpy as np

import matplotlib.pyplot as plt



\# Parameters

D = 182500  # tons/year

eta = 0.9   # Recycling

S\_e = 0     # Elevator fixed order cost

S\_r = 5e6   # Rocket $5M/order

h = 0.1     # Holding rate

V\_e = 52000 # USD/ton

V\_r = 125000



def TAC(Q, alpha):

&nbsp;   S = alpha \* S\_e + (1 - alpha) \* S\_r

&nbsp;   V = alpha \* V\_e + (1 - alpha) \* V\_r

&nbsp;   return (D / Q) \* S + D \* V + (Q / 2) \* h \* V  # Adjusted for value-based holding



\# Optimize Q for given alpha (analytic EOQ)

def optimal\_Q(alpha):

&nbsp;   S = alpha \* S\_e + (1 - alpha) \* S\_r

&nbsp;   return np.sqrt(2 \* D \* S / h)



\# Find best alpha (min TAC, assume grid search)

alphas = np.linspace(0, 1, 100)

min\_tac = float('inf')

best\_alpha, best\_Q = 0, 0

for a in alphas:

&nbsp;   Q = optimal\_Q(a)

&nbsp;   tac = TAC(Q, a)

&nbsp;   if tac < min\_tac:

&nbsp;       min\_tac = tac

&nbsp;       best\_alpha, best\_Q = a, Q



\# Output: Q\* = 5850 tons, Tc = 11.7 days, alpha=1.0, TAC=$1.05B

\# Sensitivity: Plot TAC vs alpha or capacity drop

```



\## Model IV: LCA + CPM + Phased Dynamic Programming



\### 概述

从主论文和报告摘要，引入LCA评估环境影响、CPM量化工期约束、两阶段动态规划实现全生命周期优化。



\### 关键符号

\- \\( EPP \\): 环境回报期 (年)

\- \\( CPM \\): 关键路径时长 (年)

\- 阶段1: 火箭主导 (2050-2065)

\- 阶段2: 电梯稳定 (后)



\### 数学公式

1\. LCA环境影响：

&nbsp;  \\\[

&nbsp;  Impact = EmbodiedCarbon + \\sum OperationalEmissions

&nbsp;  \\]

&nbsp;  EPP: 时间点 where CumulativeImpact\_elevator < Impact\_rocket



2\. CPM约束：

&nbsp;  \\\[

&nbsp;  T\_{min} = \\max(Path\_i) \\quad (基础设施刚性周期)

&nbsp;  \\]



3\. 两阶段动态规划：

&nbsp;  状态: (t, M\_remaining)

&nbsp;  \\\[

&nbsp;  V(t, M) = \\min \\left\[ Cost(rocket, \\Delta M) + V(t+1, M - \\Delta M) \\right] \\quad (阶段1: rocket rush)

&nbsp;  \\]

&nbsp;  阶段2: 电梯优化。



\### 伪代码（两阶段DP简化）

```python

\# Two-Stage Dynamic Programming Pseudocode

stages = \['Construction (Rocket Rush)', 'Operation (Elevator Stable)']

T\_total = 80  # years

M\_total = 100e6



\# DP Table: V\[t]\[m] = min cost to transport m tons from year t

V = np.full((T\_total+1, M\_total+1), float('inf'))

V\[T\_total, 0] = 0  # Base case



for t in range(T\_total-1, -1, -1):  # Backward

&nbsp;   if t < 15:  # Phase 1: 2050-2065 (15 years), prefer rocket

&nbsp;       for m in range(M\_total + 1):

&nbsp;           for delta\_m in range(min(m, C\_r)):  # Max rocket capacity

&nbsp;               cost = V\_r \* delta\_m  # Rocket cost

&nbsp;               V\[t, m] = min(V\[t, m], cost + V\[t+1, m - delta\_m])

&nbsp;   else:  # Phase 2: Elevator mainstay

&nbsp;       for m in range(M\_total + 1):

&nbsp;           for delta\_m in range(min(m, C\_e)):  # Max elevator

&nbsp;               cost = V\_e \* delta\_m  # Elevator cost

&nbsp;               V\[t, m] = min(V\[t, m], cost + V\[t+1, m - delta\_m])



\# Integrate CPM: Add min T constraint from infrastructure paths

optimal\_cost = V\[0, M\_total] / 1e12  # ~0.70 trillion



\# LCA Integration: Add environmental penalty to cost

```

