import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# 设置绘图风格 (美赛常用)
plt.style.use('seaborn-v0_8-whitegrid')
plt.rcParams['font.family'] = 'sans-serif'  # 避免中文乱码兼容性问题，建议图表用英文


class VectorizedLogisticsModel:
    def __init__(self):
        # --- 基础参数 ---
        self.M = 1e8  # 1亿吨
        self.r = 0.04  # 折现率 4%

        # --- 太空电梯 (SE) ---
        self.cap_se_annual = 537000  # 年运力
        self.cost_se_unit = 52000  # $52k/ton
        self.cost_se_build = 1e9  # 初始建设
        self.cost_se_fixed = 2.65e8  # $265M/yr 固定运维
        self.cost_se_repair_daily = 5e6  # $5M/day

        # 故障模型 (年化近似)
        self.se_fail_prob_annual = 1 - (1 - 0.001) ** 365  # 约 30.6% 年故障率
        self.se_repair_days_mean = 30  # 平均修30天

        # --- 火箭 (Rocket) ---
        self.cap_rocket_annual = 262500  # 年运力
        self.cost_rocket_unit = 125000  # $125k/ton
        self.cost_rocket_fixed = 2e9  # $2B/yr 固定运维
        self.rocket_fail_rate = 0.02  # 2% 失败率

    def run_fast_simulation(self, ratio, n_years=600):
        """
        向量化计算：一次性生成n_years年的状态，利用cumsum寻找结束点
        速度比逐日循环快 100-500 倍
        """
        # 1. 初始化时间轴 (0 ~ n_years)
        years = np.arange(n_years)

        # --- 太空电梯模拟 ---
        # 随机生成每年的故障状态 (0或1)
        se_failures = (np.random.random(n_years) < self.se_fail_prob_annual).astype(int)
        # 随机生成维修天数 (仅在故障年有效)
        repair_days = np.random.normal(self.se_repair_days_mean, 10, n_years)
        repair_days = np.clip(repair_days, 1, 365) * se_failures  # 只有故障年才有维修天数

        # SE 有效运行时间比例 (扣除维修时间)
        se_uptime_ratio = (365 - repair_days) / 365.0

        # SE 年实际运力
        se_annual_cap = self.cap_se_annual * se_uptime_ratio

        # SE 年成本流
        # 固定运维 + 维修费 + 变动成本(稍后算)
        cost_se_fixed = self.cost_se_fixed + (repair_days * self.cost_se_repair_daily)

        # --- 火箭模拟 ---
        # 随机波动：每年可能有 +/- 5% 的发射窗口波动
        rocket_volatility = np.random.normal(1.0, 0.05, n_years)
        rkt_annual_cap = self.cap_rocket_annual * rocket_volatility

        # --- 供需匹配 ---
        target_se = self.M * ratio
        target_rkt = self.M - target_se

        # 计算累计运力
        cumsum_se = np.cumsum(se_annual_cap)
        cumsum_rkt = np.cumsum(rkt_annual_cap)

        # 寻找完工年份 (索引)
        # np.searchsorted 极速查找第一个满足条件的位置
        if target_se > 0:
            idx_se = np.searchsorted(cumsum_se, target_se)
        else:
            idx_se = 0

        if target_rkt > 0:
            idx_rkt = np.searchsorted(cumsum_rkt, target_rkt)
        else:
            idx_rkt = 0

        # 最终工期 (取最大值)
        T_end = max(idx_se, idx_rkt) + 1

        # 如果超过模拟上限，返回上限
        if T_end >= n_years:
            return n_years, 9e15  # 惩罚值

        # --- 精确 NPV 计算 ---
        # 截取有效年份
        valid_years = np.arange(T_end)

        # 1. 计算 SE 变动成本 (按实际运量)
        # 构造每年的实际运量数组
        flow_se = np.zeros(T_end)
        flow_rkt = np.zeros(T_end)

        # 填充 SE
        if target_se > 0:
            caps = se_annual_cap[:T_end]
            cum_cap = np.cumsum(caps)
            # 修正最后一个超过 target 的值为 target
            cum_actual = np.minimum(cum_cap, target_se)
            # 差分得到每年运量
            flow_se = np.diff(cum_actual, prepend=0)

        # 填充 Rocket
        if target_rkt > 0:
            caps = rkt_annual_cap[:T_end]
            cum_cap = np.cumsum(caps)
            cum_actual = np.minimum(cum_cap, target_rkt)
            flow_rkt = np.diff(cum_actual, prepend=0)

        # --- 成本汇总 ---
        # SE 变动成本
        vc_se = flow_se * self.cost_se_unit
        # SE 固定+维修 (截取到 T_end)
        fc_se = cost_se_fixed[:T_end]

        # Rocket 总成本 = 每年固定 + 变动(含失败惩罚)
        rocket_cost_multiplier = 1 + self.rocket_fail_rate

        vc_rkt = flow_rkt * self.cost_rocket_unit * rocket_cost_multiplier
        fc_rkt = np.ones(T_end) * self.cost_rocket_fixed

        # 年现金流 (Cash Flow by Year)
        # Year 1 to T_end
        annual_cf = vc_se + fc_se + vc_rkt + fc_rkt

        # 折现
        discount_factors = 1 / ((1 + self.r) ** (valid_years + 1))  # Year 1 based
        npv_stream = np.sum(annual_cf * discount_factors)

        # 加上 Year 0 建设成本
        total_npv = self.cost_se_build + npv_stream

        return T_end, total_npv


# ==========================================
# 2. 批量运行与可视化 (Violin Plot)
# ==========================================
def run_batch_simulation():
    model = VectorizedLogisticsModel()

    scenarios = {
        "Scenario 1\n(Pure SE)": 1.0,
        "Scenario 2\n(Pure Rocket)": 0.0,
        "Scenario 3\n(Hybrid Bal.)": 0.85
    }

    N_SIMS = 500  # 现在的速度，跑 500 次只需几秒

    data_records = []

    print(f"开始极速模拟 (N={N_SIMS})...")
    for name, ratio in scenarios.items():
        for i in range(N_SIMS):
            t, npv = model.run_fast_simulation(ratio)
            data_records.append({
                "Scenario": name,
                "NPV ($ Trillion)": npv / 1e12,
                "Time (Years)": t
            })

    df = pd.DataFrame(data_records)

    # --- 绘图: Violin Plot (小提琴图) ---
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    # NPV 分布
    sns.violinplot(data=df, x="Scenario", y="NPV ($ Trillion)", ax=axes[0],
                   palette=["#87CEEB", "#FA8072", "#90EE90"], inner="quartile")
    axes[0].set_title("Distribution of Total Costs (NPV)", fontweight='bold')
    axes[0].grid(True, axis='y', linestyle='--', alpha=0.5)

    # Time 分布
    sns.violinplot(data=df, x="Scenario", y="Time (Years)", ax=axes[1],
                   palette=["#87CEEB", "#FA8072", "#90EE90"], inner="quartile")
    axes[1].set_title("Distribution of Completion Time", fontweight='bold')
    axes[1].grid(True, axis='y', linestyle='--', alpha=0.5)

    plt.tight_layout()
    plt.show()
    print("分布图生成完毕。")
    return df


# ==========================================
# 3. 敏感性分析 (Tornado Plot)
# ==========================================
def run_sensitivity_analysis():
    # 基准：混合方案 (Scenario 3)
    base_model = VectorizedLogisticsModel()
    BASE_RATIO = 0.85
    N_SIMS = 100  # 敏感性分析每次跑100取平均

    def get_avg_npv(model_instance):
        vals = [model_instance.run_fast_simulation(BASE_RATIO)[1] for _ in range(N_SIMS)]
        return np.mean(vals)

    base_npv = get_avg_npv(base_model)

    # 定义变化范围
    params = {
        'cost_rocket_fixed': [1e9, 5e9, 'Rocket Fixed Cost\n($1B - $5B/yr)'],
        'rocket_fail_rate': [0.01, 0.05, 'Rocket Fail Rate\n(1% - 5%)'],
        'r': [0.02, 0.06, 'Discount Rate\n(2% - 6%)'],
        'cost_se_fixed': [1e8, 5e8, 'SE Fixed Cost\n($0.1B - $0.5B/yr)']
    }

    results = []

    print("开始敏感性分析...")
    for param_name, (low, high, label) in params.items():
        # Low run
        model_low = VectorizedLogisticsModel()
        setattr(model_low, param_name, low)
        npv_low = get_avg_npv(model_low)

        # High run
        model_high = VectorizedLogisticsModel()
        setattr(model_high, param_name, high)
        npv_high = get_avg_npv(model_high)

        results.append({
            'Parameter': label,
            'Low': npv_low / 1e12,
            'High': npv_high / 1e12,
            'Range': abs(npv_high - npv_low) / 1e12,
            'Base': base_npv / 1e12
        })

    df_sens = pd.DataFrame(results).sort_values('Range', ascending=True)

    # --- 绘图: Tornado Diagram ---
    plt.figure(figsize=(10, 6))
    y_pos = np.arange(len(df_sens))
    base_line = df_sens['Base'].iloc[0]

    for i, row in df_sens.iterrows():
        min_val = min(row['Low'], row['High'])
        max_val = max(row['Low'], row['High'])
        plt.barh(i, max_val - min_val, left=min_val, height=0.5, color='#D3D3D3', alpha=0.5)
        if row['High'] > row['Low']:
            plt.barh(i, row['High'] - base_line, left=base_line, height=0.5, color='#3C9BC9',
                     label='High Value' if i == 0 else "")
            plt.barh(i, base_line - row['Low'], left=row['Low'], height=0.5, color='#FC757B',
                     label='Low Value' if i == 0 else "")
        else:
            plt.barh(i, row['Low'] - base_line, left=base_line, height=0.5, color='#FC757B')
            plt.barh(i, base_line - row['High'], left=row['High'], height=0.5, color='#3C9BC9')

    plt.axvline(base_line, color='k', linestyle='--', linewidth=1, label=f'Base Case (${base_line:.2f}T)')
    plt.yticks(y_pos, df_sens['Parameter'])
    plt.xlabel('Total NPV ($ Trillion)')
    plt.title('Sensitivity Analysis (Tornado Plot) - Scenario 3', fontweight='bold')
    plt.legend(loc='lower right')
    plt.grid(True, axis='x', linestyle='--', alpha=0.5)
    plt.tight_layout()
    plt.show()
    print("龙卷风图生成完毕。")


# ==========================================
# 4. [新增] 风险评估与S曲线可视化
# ==========================================
def run_risk_assessment_analysis(df):
    """
    使用 run_batch_simulation 生成的数据进行详细的风险概率评估
    绘制完成时间直方图和 S 曲线（累积分布）
    """
    print("开始详细风险评估...")

    # 筛选混合方案作为分析对象 (Scenario 3)
    target_scenario = "Scenario 3\n(Hybrid Bal.)"
    df_hybrid = df[df['Scenario'] == target_scenario]

    if df_hybrid.empty:
        print("未找到目标场景数据，跳过风险评估。")
        return

    times = df_hybrid['Time (Years)'].values
    costs = df_hybrid['NPV ($ Trillion)'].values

    # 设定假设的“预算”和“工期”阈值 (例如: 均值 + 10%)
    time_limit = np.mean(times) * 1.1
    budget_limit = np.mean(costs) * 1.1

    prob_on_time = np.sum(times <= time_limit) / len(times) * 100
    prob_on_budget = np.sum(costs <= budget_limit) / len(costs) * 100

    print(f"--- 风险分析结果 ({target_scenario.replace(chr(10), ' ')}) ---")
    print(f"平均工期: {np.mean(times):.1f} 年, 阈值: {time_limit:.1f} 年 -> 按时概率: {prob_on_time:.1f}%")
    print(f"平均成本: ${np.mean(costs):.2f}T, 阈值: ${budget_limit:.2f}T -> 预算内概率: {prob_on_budget:.1f}%")

    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    # 图1: 完成时间概率分布直方图
    sns.histplot(times, kde=True, ax=axes[0], color='#2E8B57', bins=20)
    axes[0].axvline(time_limit, color='r', linestyle='--', label=f'Deadline ({time_limit:.1f}y)')
    axes[0].set_title(f'Probability Distribution of Completion Time\n{target_scenario}', fontweight='bold')
    axes[0].set_xlabel('Time (Years)')
    axes[0].legend()

    # 图2: 成本和工期的 S 曲线 (CDF)
    # 归一化处理以便在同一张图显示形状
    sorted_time = np.sort(times)
    sorted_cost = np.sort(costs)
    y_vals = np.arange(1, len(sorted_time) + 1) / len(sorted_time)

    ax2 = axes[1]
    ax2.plot(sorted_time, y_vals, label='Time CDF', color='#2E8B57', linewidth=2)
    ax2.set_xlabel('Time (Years)', color='#2E8B57', fontweight='bold')
    ax2.set_ylabel('Cumulative Probability', fontweight='bold')
    ax2.tick_params(axis='x', labelcolor='#2E8B57')

    # 双轴显示成本
    ax3 = ax2.twiny()
    ax3.plot(sorted_cost, y_vals, label='Cost CDF', color='#FA8072', linewidth=2, linestyle='--')
    ax3.set_xlabel('Cost (NPV $ Trillion)', color='#FA8072', fontweight='bold')
    ax3.tick_params(axis='x', labelcolor='#FA8072')

    # 添加图例
    lines, labels = ax2.get_legend_handles_labels()
    lines2, labels2 = ax3.get_legend_handles_labels()
    ax2.legend(lines + lines2, labels + labels2, loc='center right')

    axes[1].set_title('Risk S-Curves (Cumulative Probability)', fontweight='bold')
    axes[1].grid(True, linestyle='--', alpha=0.5)

    plt.tight_layout()
    plt.show()
    print("风险评估图表生成完毕。")


# ==========================================
# 5. [新增] 风险矩阵 (Risk Matrix)
# ==========================================
def run_risk_matrix_analysis():
    """
    通过网格搜索不同的故障概率和严重程度，绘制风险矩阵
    """
    print("开始生成风险矩阵...")
    base_ratio = 0.85  # Hybrid Bal.

    # 定义风险维度
    # X轴: 故障概率 (Probability) - 年故障率
    probs = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6]
    # Y轴: 严重程度 (Severity) - 平均维修天数
    severities = [15, 30, 45, 60, 90]

    # 存储结果矩阵 (NPV Impact)
    npv_matrix = np.zeros((len(severities), len(probs)))

    for i, sev in enumerate(severities):
        for j, prob in enumerate(probs):
            # 临时实例化模型并修改参数
            model = VectorizedLogisticsModel()
            model.se_fail_prob_annual = prob
            model.se_repair_days_mean = sev

            # 运行模拟 (N=50 取平均)
            npvs = [model.run_fast_simulation(base_ratio)[1] for _ in range(50)]
            npv_matrix[i, j] = np.mean(npvs) / 1e12  # 转换为万亿

    # 绘图
    plt.figure(figsize=(10, 8))
    sns.heatmap(npv_matrix, annot=True, fmt=".2f", cmap="YlOrRd",
                xticklabels=probs, yticklabels=severities)

    plt.title('Risk Matrix: Impact of SE Failure on Total Cost (NPV $T)', fontweight='bold')
    plt.xlabel('SE Annual Failure Probability', fontweight='bold')
    plt.ylabel('SE Mean Repair Duration (Days)', fontweight='bold')
    plt.tight_layout()
    plt.show()
    print("风险矩阵生成完毕。")


if __name__ == "__main__":
    # 1. 运行批量分布模拟 (返回数据用于后续分析)
    df_results = run_batch_simulation()

    # 2. 运行敏感性分析
    run_sensitivity_analysis()

    # 3. [新增] 运行详细风险评估 (直方图 & S曲线)
    run_risk_assessment_analysis(df_results)

    # 4. [新增] 运行风险矩阵分析
    run_risk_matrix_analysis()