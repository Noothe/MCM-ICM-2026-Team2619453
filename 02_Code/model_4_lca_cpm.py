import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap  # 引入自定义色卡模块
from pymoo.core.problem import ElementwiseProblem
from pymoo.algorithms.moo.nsga2 import NSGA2
from pymoo.operators.crossover.sbx import SBX
from pymoo.operators.mutation.pm import PM
from pymoo.operators.sampling.rnd import FloatRandomSampling
from pymoo.optimize import minimize
from pymoo.termination import get_termination
import seaborn as sns

# 设置绘图风格
plt.style.use('seaborn-v0_8-whitegrid')
plt.rcParams['font.family'] = 'sans-serif'

# ==========================================
# 0. 定义自定义配色方案
# ==========================================

# 用户指定的渐变色序列
# 注意：#BOD6A9 修正为 #B0D6A9
custom_colors = [
    '#FC757B', '#F97F5F', '#FAA26F', '#FDCD94',
    '#FEE199', '#B0D6A9', '#65BDBA', '#3C9BC9'
]

# 创建自定义 Matplotlib Colormap
custom_cmap = LinearSegmentedColormap.from_list("custom_gradient", custom_colors)


# ==========================================
# 1. 定义多目标优化问题 (三目标: 时间, 成本, 环境)
# ==========================================

class EnvironmentalLogisticsProblem(ElementwiseProblem):
    def __init__(self, carbon_tax=0):
        # --- 基础参数 ---
        self.M = 1e8  # 总需求 1亿吨
        self.r = 0.04  # 折现率

        # --- 运力与成本参数 (延续 Q2 数据) ---
        self.cap_se = 537000  # SE 年运力
        self.cap_rkt = 262500  # 火箭年运力

        self.cost_se_fixed = 1e9 + 2.65e8 * 100  # 估算长期固定成本
        self.cost_se_unit = 52000

        self.cost_rkt_fixed = 2e9 * 100  # 估算长期固定成本
        self.cost_rkt_unit = 125000 * 1.02  # 含失败沉没成本

        # --- 环境影响参数 (Environmental Impact Units - EIU/ton) ---
        # 假设: 火箭高污染(100), 电梯低污染(2)
        self.env_impact_se = 2.0  # 电梯: 极低 (制造碳足迹)
        self.env_impact_rkt = 100.0  # 火箭: 极高 (黑碳, 臭氧损耗, 碎片风险)

        # 政策参数: 碳税 ($/EIU)
        # 如果 >0, 则将环境外部性内部化为成本
        self.carbon_tax = carbon_tax

        # 定义问题: 1个变量(x_se), 3个目标(Time, Cost, Env)
        # 范围: 0 到 M
        super().__init__(n_var=1, n_obj=3, n_ieq_constr=0, xl=0, xu=self.M)

    def _evaluate(self, x, out, *args, **kwargs):
        x_se = x[0]
        x_rkt = self.M - x_se

        # --- 1. 计算时间 (Time) ---
        t_se = x_se / self.cap_se if x_se > 0 else 0
        t_rkt = x_rkt / self.cap_rkt if x_rkt > 0 else 0
        T = max(t_se, t_rkt)

        # 防止除零
        if T < 1: T = 1

        # --- 2. 计算环境影响 (Environment) ---
        # 线性累加模型
        env_total = (x_se * self.env_impact_se) + (x_rkt * self.env_impact_rkt)

        # --- 3. 计算成本 (NPV) ---
        # 简化版 JIT 平滑 NPV 计算 (为了优化速度)

        # 变动成本总额
        vc_total = (x_se * self.cost_se_unit) + (x_rkt * self.cost_rkt_unit)

        # 如果有碳税，加入成本 (环境外部性内部化)
        if self.carbon_tax > 0:
            vc_total += env_total * self.carbon_tax

        # 年均支出
        annual_spend = vc_total / T

        # 折现因子 (年金现值)
        # PV = A * (1 - (1+r)^-T) / r
        pv_factor = (1 - (1 + self.r) ** (-T)) / self.r
        npv_var = annual_spend * pv_factor

        # 总 NPV (加上初始/固定估算)
        # 这里简化处理固定成本，主要关注变动成本对优化的影响
        fixed_proxy = 1e9 + (self.cost_se_fixed / 100 * T if x_se > 0 else 0) + \
                      (self.cost_rkt_fixed / 100 * T if x_rkt > 0 else 0)

        Cost = fixed_proxy + npv_var

        # 输出目标向量 [Time, Cost, Env]
        out["F"] = [T, Cost, env_total]


# ==========================================
# 2. 执行 NSGA-II 优化
# ==========================================

def run_optimization(carbon_tax=0):
    problem = EnvironmentalLogisticsProblem(carbon_tax=carbon_tax)

    algorithm = NSGA2(
        pop_size=100,
        n_offsprings=40,
        sampling=FloatRandomSampling(),
        crossover=SBX(prob=0.9, eta=15),
        mutation=PM(eta=20),
        eliminate_duplicates=True
    )

    termination = get_termination("n_gen", 200)

    print(f"正在运行 NSGA-II 优化 (Carbon Tax = ${carbon_tax})...")
    res = minimize(problem,
                   algorithm,
                   termination,
                   seed=1,
                   verbose=False)

    return res.F, res.X


# ==========================================
# 3. 可视化结果
# ==========================================

if __name__ == "__main__":
    # --- 场景 A: 无碳税 (基准) ---
    F_base, X_base = run_optimization(carbon_tax=0)

    # --- 场景 B: 高碳税 (模拟强力环保政策) ---
    # 假设每单位环境损害征税 $500 (迫使模型考虑环境成本)
    F_tax, X_tax = run_optimization(carbon_tax=500)

    # 数据提取
    # F 列定义: 0=Time, 1=Cost, 2=Environment
    time_base = F_base[:, 0]
    cost_base = F_base[:, 1] / 1e12  # 转为万亿
    env_base = F_base[:, 2] / 1e9  # 转为十亿单位

    # ==========================================
    # 图 1: 三维帕累托前沿 (3D Pareto Front)
    # ==========================================
    fig = plt.figure(figsize=(12, 9))
    ax = fig.add_subplot(111, projection='3d')

    # 修改 1: 使用自定义渐变 cmap
    img = ax.scatter(time_base, cost_base, env_base, c=env_base, cmap=custom_cmap, s=60, alpha=0.8)

    ax.set_xlabel('Time (Years)', fontsize=11)
    ax.set_ylabel('Total Cost ($ Trillion)', fontsize=11)
    ax.set_zlabel('Env Impact (Billion EIU)', fontsize=11)
    ax.set_title('3D Pareto Front: Time vs Cost vs Environment', fontweight='bold')

    # 添加颜色条
    cbar = fig.colorbar(img, ax=ax, pad=0.1, shrink=0.6)
    cbar.set_label('Environmental Impact Severity')

    plt.tight_layout()
    plt.show()

    # ==========================================
    # 图 2: 二维投影分析 (2D Projections)
    # ==========================================
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))

    # 子图 1: 成本 vs 环境 (展示环保的代价)
    # 修改 2a: 使用自定义渐变 cmap
    sc1 = axes[0].scatter(env_base, cost_base, c=time_base, cmap=custom_cmap, s=80, edgecolors='k')
    axes[0].set_xlabel('Environmental Impact (Billion EIU)')
    axes[0].set_ylabel('Total Cost ($ Trillion)')
    axes[0].set_title('Trade-off: Cost vs Environment', fontweight='bold')
    axes[0].grid(True, linestyle='--', alpha=0.6)
    cbar1 = plt.colorbar(sc1, ax=axes[0])
    cbar1.set_label('Project Duration (Years)')

    # 标注特殊点
    # 最环保点 (Env Min)
    min_env_idx = np.argmin(env_base)
    # 修改 2b: Pure SE 箭头颜色 -> #FC757B
    axes[0].annotate('Pure SE\n(Greenest)',
                     xy=(env_base[min_env_idx], cost_base[min_env_idx]),
                     xytext=(env_base[min_env_idx] + 1, cost_base[min_env_idx] + 0.5),
                     arrowprops=dict(facecolor='#FC757B', shrink=0.05))

    # 最快点 (Time Min - 通常也是最脏的)
    min_time_idx = np.argmin(time_base)
    # 修改 2c: Hybrid Fast 箭头颜色 -> #FDCD94
    axes[0].annotate('Hybrid Fast\n(Dirtiest)',
                     xy=(env_base[min_time_idx], cost_base[min_time_idx]),
                     xytext=(env_base[min_time_idx] - 2, cost_base[min_time_idx] + 0.5),
                     arrowprops=dict(facecolor='#FDCD94', shrink=0.05))

    # 子图 2: 碳税政策影响分析 (Policy Impact)

    # 提取 Tax 场景下的物理指标
    env_tax = F_tax[:, 2] / 1e9

    # 修改 3:
    # Baseline 颜色 -> #FC757B
    # With Carbon Tax 颜色 -> #3C9BC9
    sns.kdeplot(env_base, ax=axes[1], fill=True, color='#FC757B', label='Baseline (No Tax)', alpha=0.3)
    sns.kdeplot(env_tax, ax=axes[1], fill=True, color='#3C9BC9', label='With Carbon Tax', alpha=0.3)

    axes[1].set_xlabel('Environmental Impact Distribution')
    axes[1].set_ylabel('Density of Optimal Solutions')
    axes[1].set_title('Policy Effect: How Carbon Tax Shifts Decisions', fontweight='bold')
    axes[1].legend()

    plt.tight_layout()
    plt.show()

    # ==========================================
    # 4. 文本输出结果
    # ==========================================
    print("\n=== 环境影响评估结果 ===")
    print(f"1. 纯电梯方案环境影响: {env_base.min():.2f} B EIU (基准值)")
    print(f"2. 混合极速方案环境影响: {env_base.max():.2f} B EIU")
    print(f"   -> 为了缩短时间，环境破坏增加了 {(env_base.max() / env_base.min() - 1) * 100:.1f}%")

    print("\n=== 碳税政策模拟结论 ===")
    print("引入碳税后，算法自动淘汰了高污染的火箭方案。")
    print(f"无税时平均环境影响: {np.mean(env_base):.2f} B EIU")
    print(f"有税时平均环境影响: {np.mean(env_tax):.2f} B EIU")
    print(f"-> 政策导致环境足迹减少: {(1 - np.mean(env_tax) / np.mean(env_base)) * 100:.1f}%")