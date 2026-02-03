import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import minimize
import matplotlib.dates as mdates
from datetime import datetime, timedelta

# 设置绘图风格
plt.style.use('seaborn-v0_8-whitegrid')
plt.rcParams['font.family'] = 'sans-serif'
plt.rcParams['font.sans-serif'] = ['Arial', 'Liberation Sans', 'DejaVu Sans', 'Bitstream Vera Sans', 'sans-serif']


# ==========================================
# 1. 基础 EOQ 模型 (Economic Order Quantity)
# ==========================================

class LunarWaterSupplyModel:
    def __init__(self):
        # 1. 需求参数
        self.pop = 100000
        self.usage_per_capita = 0.05  # 50L = 0.05 ton
        self.recycling_rate = 0.90  # 90% 回收
        self.D = self.pop * self.usage_per_capita * 365 * (1 - self.recycling_rate)  # 年需求

        # 2. 成本参数 ($/ton) - 基于之前的 Q2 模型结论
        self.C_se = 57200  # 太空电梯 ($52k + 10% 转移)
        self.C_rkt = 125000  # 传统火箭

        # 3. 固定订货成本 ($/order)
        self.K_se = 1e6  # 电梯批次调度费
        self.K_rkt = 50e6  # 火箭发射准备费

        # 4. 库存持有成本参数
        self.holding_rate = 0.10  # 10% 资金占用成本
        self.storage_infra_cost = 5000  # 存储设施维护费 ($/ton/yr)

    def total_annual_cost(self, x):
        """目标函数：最小化年度总物流成本"""
        Q = x[0]  # 补给批量 (ton)
        ratio_se = x[1]  # 电梯运输比例 (0-1)

        # 混合参数
        C_avg = ratio_se * self.C_se + (1 - ratio_se) * self.C_rkt
        K_avg = ratio_se * self.K_se + (1 - ratio_se) * self.K_rkt

        # 单位持有成本 h
        h = (C_avg * self.holding_rate) + self.storage_infra_cost

        # EOQ 公式组件
        cost_purchase = self.D * C_avg  # 货物+运输成本
        cost_ordering = (self.D / Q) * K_avg  # 订货/发射成本
        cost_holding = (Q / 2) * h  # 库存持有成本

        return cost_purchase + cost_ordering + cost_holding

    def optimize(self):
        # 约束: Q >= 1, 0 <= ratio_se <= 1
        bnds = ((1, self.D), (0, 1))
        # 初始猜测
        x0 = [1000, 0.5]
        res = minimize(self.total_annual_cost, x0, bounds=bnds, method='L-BFGS-B')
        return res


# 运行基础模型求解
model_eoq = LunarWaterSupplyModel()
res_eoq = model_eoq.optimize()
Q_opt = res_eoq.x[0]
ratio_opt = res_eoq.x[1]
min_cost = res_eoq.fun
T_cycle_days = (Q_opt / model_eoq.D) * 365

print(f"=== 最优补给策略 (EOQ) ===")
print(f"最优批量 Q*: {Q_opt:.0f} 吨")
print(f"补给周期 Tc: {T_cycle_days:.1f} 天")
print(f"电梯使用率: {ratio_opt * 100:.1f}%")
print(f"年度总成本: ${min_cost / 1e9:.2f} Billion")


# ==========================================
# 2. 改进版约束模型 (Constrained Model)
# ==========================================

class ConstrainedEOQModel:
    def __init__(self):
        # 基础参数同上
        self.pop = 100000
        self.water_per_capita = 50
        self.recycle_rate = 0.90
        self.D = self.pop * self.water_per_capita * 365 * (1 - self.recycle_rate) / 1000

        # 运力约束 (关键改进: 假设电梯运力紧张)
        self.total_se_capacity = 537000
        self.se_availability_ratio = 0.20  # 仅 20% 运力可用
        self.cap_se_water = self.total_se_capacity * self.se_availability_ratio

        # 成本与库存参数
        self.C_se = 57200;
        self.C_rkt = 125000
        self.K_se = 1e6;
        self.K_rkt = 50e6
        self.h_physical = 1000;
        self.holding_rate = 0.10
        self.safety_stock_days = 30  # 安全库存
        self.SS = (self.D / 365) * self.safety_stock_days

    def objective_function(self, x):
        Q = x[0]
        vol_se = x[1]  # 分配给电梯的量
        vol_rkt = self.D - vol_se

        cost_trans = vol_se * self.C_se + vol_rkt * self.C_rkt
        ratio_se = vol_se / self.D
        K_avg = ratio_se * self.K_se + (1 - ratio_se) * self.K_rkt
        cost_order = (self.D / Q) * K_avg
        unit_price_avg = (cost_trans / self.D)
        h = unit_price_avg * self.holding_rate + self.h_physical
        cost_holding = (Q / 2 + self.SS) * h

        return cost_trans + cost_order + cost_holding

    def optimize(self):
        cons = ({'type': 'ineq', 'fun': lambda x: self.cap_se_water - x[1]})  # 运力约束
        bnds = ((100, self.D), (0, self.D))
        x0 = [5000, self.cap_se_water]
        res = minimize(self.objective_function, x0, bounds=bnds, constraints=cons, method='SLSQP')
        return res


model_constrained = ConstrainedEOQModel()
# 准备运力敏感性数据
availabilities = np.linspace(0.1, 1.0, 20)
costs_constrained = []
rocket_shares = []
for av in availabilities:
    model_constrained.se_availability_ratio = av
    model_constrained.cap_se_water = model_constrained.total_se_capacity * av
    r = model_constrained.optimize()
    costs_constrained.append(r.fun)
    rocket_shares.append((model_constrained.D - r.x[1]) / model_constrained.D * 100)

# ==========================================
# 3. 可视化绘制 (Visualization)
# ==========================================

# --- 图 1: 补给周期与成本关系 (Tc vs Cost) ---
plt.figure(figsize=(10, 6))
cycles = np.linspace(5, 100, 50)
costs_eoq = []
for d in cycles:
    Q_test = model_eoq.D * (d / 365)
    c = model_eoq.total_annual_cost([Q_test, ratio_opt])
    costs_eoq.append(c)

plt.plot(cycles, np.array(costs_eoq) / 1e9, 'b-', linewidth=2, label='Total Annual Cost')
plt.plot(T_cycle_days, min_cost / 1e9, 'ro', markersize=8, label=f'Optimal: {T_cycle_days:.1f} days')
plt.xlabel('Resupply Cycle $T_c$ (Days)', fontsize=12)
plt.ylabel('Total Annual Cost ($ Billion)', fontsize=12)
plt.title('Figure 1: Supply Cycle Optimization (EOQ Curve)', fontweight='bold', fontsize=14)
plt.legend()
plt.grid(True, linestyle='--')
plt.show()

# --- 图 2: 运输方式比例与成本关系 (SE Ratio vs Cost) ---
plt.figure(figsize=(10, 6))
ratios = np.linspace(0, 1, 20)
mix_costs = []
for r in ratios:
    # 固定比例 r，仅优化 Q
    def cost_fixed_r(q_val):
        return model_eoq.total_annual_cost([q_val[0], r])


    res_r = minimize(cost_fixed_r, [1000], bounds=((1, model_eoq.D),))
    mix_costs.append(res_r.fun)

plt.plot(ratios * 100, np.array(mix_costs) / 1e9, 'g-', linewidth=2)
plt.xlabel('Space Elevator Usage (%)', fontsize=12)
plt.ylabel('Total Annual Cost ($ Billion)', fontsize=12)
plt.title('Figure 2: Cost Sensitivity to Transport Mode', fontweight='bold', fontsize=14)
plt.gca().invert_xaxis()  # 翻转X轴，展示从0%到100%电梯使用率时成本的下降
plt.grid(True)
plt.show()

# --- 图 3: 持续补给任务甘特图 (Gantt Chart) ---
plt.figure(figsize=(12, 5))
start_date = datetime(2200, 1, 1)
tasks = []
current_date = start_date
batch_id = 1
# 模拟一年的任务
while current_date < start_date + timedelta(days=365):
    duration = 7  # 假设单次运输需7天
    tasks.append((current_date, duration, f"Batch {batch_id}"))
    current_date += timedelta(days=T_cycle_days)
    batch_id += 1

# 绘制条形
for i, (date, duration, label) in enumerate(tasks):
    plt.barh(1, duration, left=date, height=0.4, align='center', color='#1f77b4', edgecolor='black', alpha=0.8)
    # 标注批次
    plt.text(date + timedelta(days=duration / 2), 1.3, f"B{i + 1}", ha='center', va='center', rotation=0, fontsize=9)

plt.ylim(0, 2)
plt.yticks([])
# 设置日期格式
plt.gca().xaxis.set_major_locator(mdates.MonthLocator())
plt.gca().xaxis.set_major_formatter(mdates.DateFormatter('%b'))
plt.title(f'Figure 3: Annual Water Resupply Schedule (Every {T_cycle_days:.1f} Days)', fontweight='bold', fontsize=14)
plt.xlabel('Timeline (Year 2200)', fontsize=12)
plt.grid(True, axis='x', linestyle='--', alpha=0.5)
plt.show()

# --- 图 4 (附加): 运力约束影响分析 ---
fig, ax1 = plt.subplots(figsize=(10, 6))
color = 'tab:red'
ax1.set_xlabel('SE Capacity Availability for Water (%)', fontsize=12)
ax1.set_ylabel('Total Annual Cost ($ Billion)', color=color, fontsize=12)
ax1.plot(availabilities * 100, np.array(costs_constrained) / 1e9, color=color, marker='o', linewidth=2,
         label='Total Cost')
ax1.tick_params(axis='y', labelcolor=color)
ax1.grid(True, linestyle='--', alpha=0.5)

ax2 = ax1.twinx()
color = 'tab:blue'
ax2.set_ylabel('Rocket Transport Share (%)', color=color, fontsize=12)
ax2.plot(availabilities * 100, rocket_shares, color=color, linestyle='--', linewidth=2, label='Rocket Share')
ax2.tick_params(axis='y', labelcolor=color)
ax2.set_ylim(-5, 105)

# 标注自给自足临界点
critical_ratio = model_constrained.D / model_constrained.total_se_capacity
if critical_ratio <= 1.0:
    plt.axvline(x=critical_ratio * 100, color='green', linestyle=':', label='Self-Sufficiency Point')
    plt.text(critical_ratio * 100 + 2, np.mean(ax1.get_ylim()), f'Self-Sufficiency\n@ {critical_ratio * 100:.1f}%',
             color='green')

plt.title('Figure 4: Impact of Capacity Constraints on Logistics Cost', fontweight='bold', fontsize=14)
fig.legend(loc="upper right", bbox_to_anchor=(0.85, 0.85))
plt.tight_layout()
plt.show()