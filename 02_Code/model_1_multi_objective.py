import numpy as np
import matplotlib.pyplot as plt
from pymoo.core.problem import ElementwiseProblem
from pymoo.algorithms.moo.nsga2 import NSGA2
from pymoo.optimize import minimize
from pymoo.operators.sampling.rnd import FloatRandomSampling


# from pymoo.termination import get_termination # 原代码未实际使用此行，保留原样
# from scipy.optimize import minimize as scipy_minimize # 原代码未实际使用此行，保留原样


# ==========================================
# 1. 核心模型: 引入“平滑运营”逻辑
# ==========================================

class LogisticsModel:
    def __init__(self):
        # 基础参数
        self.M = 1e8  # 总需求 1亿吨
        self.r = 0.04  # 折现率 4% (关键参数)

        # 太空电梯 (SE)
        self.cap_se_max = 537000  # 年最大运力
        self.cost_se_fixed = 1e9  # 固定建设成本 (Year 0)
        self.cost_se_unit = 52000  # 单位变动成本 ($52k/ton)

        # 火箭 (Rocket)
        self.cap_rocket_max = 262500  # 年最大运力
        self.cost_rocket_unit = 125000  # 单位变动成本 ($125k/ton)

        # 敏感性因子
        self.sens_factors = {
            'demand': 1.0, 'se_cap': 1.0, 'rocket_cost': 1.0, 'discount_rate': 1.0
        }

    def evaluate(self, x_se, detailed=False):
        """
        计算给定电梯分配量 x_se 下的时间和净现值(NPV)
        采用 [工期对齐 + 现金流平滑] 策略
        """
        # --- A. 应用敏感性系数 ---
        M = self.M * self.sens_factors['demand']
        cap_se_max = self.cap_se_max * self.sens_factors['se_cap']
        cost_rocket_unit = self.cost_rocket_unit * self.sens_factors['rocket_cost']
        r = self.r * self.sens_factors['discount_rate']

        # --- B. 物理量计算 ---
        x_se = np.clip(x_se, 0, M)
        x_rocket = M - x_se

        # 1. 计算"最短理论工期" (全速运行所需时间)
        t_req_se = x_se / cap_se_max if cap_se_max > 0 and x_se > 0 else 0
        t_req_rocket = x_rocket / self.cap_rocket_max if x_rocket > 0 else 0

        # 2. 实际项目工期 (木桶效应)
        # 项目总时长由最慢的那个系统决定
        T_final = max(t_req_se, t_req_rocket)

        if T_final < 1e-6: return 0, 0  # 处理 x=0 边界

        # --- C. 经济学计算 (JIT 运营策略) ---
        # 核心逻辑：两个系统都在 T_final 时间内均匀完成各自的任务
        # 这样可以推迟现金流，降低 NPV，是最优运营策略

        # 变动成本总额 (Total Variable Cost, Nominal)
        total_vc_se = x_se * self.cost_se_unit
        total_vc_rocket = x_rocket * cost_rocket_unit

        # 年均支出 (Annual Spending)
        # 假设从 Year 1 到 Year T_final 均匀支出
        annual_spend_se = total_vc_se / T_final
        annual_spend_rocket = total_vc_rocket / T_final
        total_annual_spend = annual_spend_se + annual_spend_rocket

        # --- D. 精确 NPV 折现 ---
        # 现金流模型:
        # Year 0: 固定成本
        # Year 1 -> Year floor(T): 全额年金
        # Year fractional: 残余部分

        full_years = int(np.floor(T_final))
        fraction = T_final - full_years

        # 1. 构造时间向量 (1, 2, ..., full_years)
        t_vec = np.arange(1, full_years + 1)

        # 2. 完整年份的折现值求和
        # PV = sum( C / (1+r)^t )
        discount_factors = 1 / ((1 + r) ** t_vec)
        pv_annual_stream = total_annual_spend * np.sum(discount_factors)

        # 3. 最后一个残余年份的折现值
        # 支出额 = 年均支出 * 小数年份
        # 时间点 = T_final (或者 full_years + 1, 实际上如果项目在第 130.5年结束，资金通常算在第131年流出或均匀分布)
        # 为了保守起见，假设残余资金在第 full_years + 1 年流出
        if fraction > 0:
            pv_remainder = (total_annual_spend * fraction) / ((1 + r) ** (full_years + 1))
        else:
            pv_remainder = 0

        # 4. 固定成本 (Year 0, 不折现)
        fixed_cost = self.cost_se_fixed if x_se > 0 else 0

        npv_total = fixed_cost + pv_annual_stream + pv_remainder

        if detailed:
            return T_final, npv_total, annual_spend_se, annual_spend_rocket
        return T_final, npv_total


# ==========================================
# 2. NSGA-II 求解 (保持不变)
# ==========================================

class MoonProblem(ElementwiseProblem):
    def __init__(self, model):
        self.model = model
        super().__init__(n_var=1, n_obj=2, n_ieq_constr=0, xl=0, xu=model.M)

    def _evaluate(self, x, out, *args, **kwargs):
        T, NPV = self.model.evaluate(x[0])
        out["F"] = [T, NPV]


def solve_nsga2(model):
    problem = MoonProblem(model)
    # 增加种群和迭代数以获得更平滑的前沿
    algorithm = NSGA2(pop_size=150, n_offsprings=50, sampling=FloatRandomSampling(), eliminate_duplicates=True)
    res = minimize(problem, algorithm, ('n_gen', 200), seed=42, verbose=False)
    sorted_idx = np.argsort(res.F[:, 0])
    return res.X[sorted_idx], res.F[sorted_idx]


# ==========================================
# 3. 主程序与高级图表
# ==========================================

if __name__ == "__main__":
    model = LogisticsModel()

    # 1. 运行优化
    print("正在计算最优前沿 (NSGA-II)...")
    pareto_x, pareto_f = solve_nsga2(model)

    # 2. 场景决策逻辑 (归一化评分)
    f_t, f_c = pareto_f[:, 0], pareto_f[:, 1]
    norm_t = (f_t - f_t.min()) / (f_t.max() - f_t.min())
    norm_c = (f_c - f_c.min()) / (f_c.max() - f_c.min())

    # --- 场景 A: 紧急部署 (Emergency) ---
    # 权重: 时间 0.8 / 成本 0.2
    idx_a = np.argmin(0.8 * norm_t + 0.2 * norm_c)
    x_a = pareto_x[idx_a][0]
    # 获取详细运营数据
    T_a, NPV_a, rate_se_a, rate_rkt_a = model.evaluate(x_a, detailed=True)

    # --- 场景 B: 商业运营 (Business) ---
    # 权重: 时间 0.2 / 成本 0.8
    idx_b = np.argmin(0.2 * norm_t + 0.8 * norm_c)
    x_b = pareto_x[idx_b][0]
    # 获取详细运营数据
    T_b, NPV_b, rate_se_b, rate_rkt_b = model.evaluate(x_b, detailed=True)

    # --- 场景 C: 均衡发展 (Balanced / Knee Point) ---
    # 距离理想点最近
    idx_c = np.argmin(np.sqrt(norm_t ** 2 + norm_c ** 2))
    x_c = pareto_x[idx_c][0]
    # 获取详细运营数据
    T_c, NPV_c, rate_se_c, rate_rkt_c = model.evaluate(x_c, detailed=True)


    # ==========================================
    # 3. 详细输出打印
    # ==========================================

    def print_scenario(name, x_val, T, NPV, r_se, r_rkt):
        print(f"\n[{name}]")
        print(f"  > 物资分配 : 电梯 {(x_val / model.M) * 100:5.1f}% | 火箭 {((model.M - x_val) / model.M) * 100:5.1f}%")
        print(f"  > 完工时间 : {T:5.1f} 年 (约 {2050 + int(T)} 年完工)")
        print(f"  > 总成 本(NPV): ${NPV / 1e12:5.3f} Trillion (万亿)")
        print(
            f"  > 年均投入 : 电梯 ${r_se / 1e9:5.1f}B + 火箭 ${r_rkt / 1e9:5.1f}B = Total ${(r_se + r_rkt) / 1e9:5.1f} Billion/yr")


    print("=" * 60)
    print("2050 月球基地物流方案评估报告 (r=4%)")
    print("=" * 60)

    # 打印 A, B, C
    print_scenario("场景 A: 紧急部署 (时间优先)", x_a, T_a, NPV_a, rate_se_a, rate_rkt_a)
    print_scenario("场景 B: 商业运营 (成本优先)", x_b, T_b, NPV_b, rate_se_b, rate_rkt_b)
    print_scenario("场景 C: 均衡发展 (推荐方案)", x_c, T_c, NPV_c, rate_se_c, rate_rkt_c)

    print("-" * 60)

    # ==========================================
    # 4. 绘图 (包含A, B, C三点)
    # ==========================================
    fig = plt.figure(figsize=(16, 7))

    # Subplot 1: Pareto 前沿
    ax1 = fig.add_subplot(1, 2, 1)
    ax1.plot(f_t, f_c / 1e12, 'b-', lw=2, alpha=0.7, label='Pareto Frontier')

    # 标记 A, B, C (修改了颜色)
    # A: Emergency -> #FC757B
    # B: Business -> #FDCD94
    # C: Balanced -> #3C9BC9
    ax1.scatter(T_a, NPV_a / 1e12, c='#FC757B', s=150, marker='*', label='A: Emergency')
    ax1.scatter(T_b, NPV_b / 1e12, c='#FDCD94', s=120, marker='o', label='B: Business')
    ax1.scatter(T_c, NPV_c / 1e12, c='#3C9BC9', s=150, marker='D', edgecolors='k', label='C: Balanced')

    ax1.set_xlabel('Project Duration (Years)')
    ax1.set_ylabel('Total NPV ($ Trillion)')
    ax1.set_title('Optimization Results: Time vs Cost')
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    # Subplot 2: 年现金流对比 (Stackplot - 以场景 C 为例)
    ax2 = fig.add_subplot(1, 2, 2)
    # 构造绘图数据 (Scenario C)
    years = np.arange(int(T_c) + 10)
    cf_se_plot = np.zeros_like(years, dtype=float)
    cf_rkt_plot = np.zeros_like(years, dtype=float)

    # Year 0 Fixed
    if x_c > 0: cf_se_plot[0] = model.cost_se_fixed

    # Year 1 -> End
    end_idx = int(np.floor(T_c))
    cf_se_plot[1:end_idx + 1] = rate_se_c
    cf_rkt_plot[1:end_idx + 1] = rate_rkt_c
    # Remainder
    fraction = T_c - end_idx
    if fraction > 0:
        cf_se_plot[end_idx + 1] = rate_se_c * fraction
        cf_rkt_plot[end_idx + 1] = rate_rkt_c * fraction

    ax2.stackplot(years, cf_se_plot / 1e9, cf_rkt_plot / 1e9,
                  labels=['Space Elevator', 'Rocket'],
                  colors=['#65BDBA', '#FAA26F'], alpha=0.8)

    ax2.set_title(f'Annual Cash Flow Profile (Scenario C: Balanced)')
    ax2.set_xlabel('Year')
    ax2.set_ylabel('Expenditure ($ Billion/yr)')
    ax2.legend()
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.show()