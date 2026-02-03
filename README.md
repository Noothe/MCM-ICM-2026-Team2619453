# MCM/ICM 2026 参赛成果
**队伍号**：Team 2619453  
**赛题类型**：Problem B  
**参赛年份**：2026  
**成果亮点**：针对2050年10万人月球基地1亿吨物资运输需求，提出「HTOM-LB混合运输优化模型」，通过多目标优化（NSGA-II）、蒙特卡洛风险模拟、EOQ库存管理、LCA生命周期评估，实现时间、成本、风险、环境四大维度的平衡，最终给出「分阶段混合运输」战略路线图。

## 一、仓库目录说明
本仓库包含美赛B题完整参赛成果，文件按功能分类存放，可直接复现模型求解与分析结果：
```
├── 01_Paper/                # 论文相关文件（终版论文、论文素材源文件）
│   ├── MCM_Paper.pdf        # 完整参赛终版论文（含模型推导、结果分析、战略路线图）
│   └── Paper_Source/        # 论文素材源文件
│       └── Paper_Source.docx # 论文撰写过程中的素材/草稿/数据引用底稿
├── 02_Code/                 # 核心建模求解代码（按模型维度拆分）
│   ├── requirements.md      # 项目依赖清单（Python库版本及安装说明）
│   ├── model_1_multi_objective.py  # 模型1：多目标成本-进度优化（NSGA-II算法）
│   ├── model_2_stochastic_risk.py  # 模型2：随机风险与可靠性分析（蒙特卡洛模拟）
│   ├── model_3_eoq_water.py       # 模型3：水资源补给EOQ库存管理模型
│   └── model_4_lca_cpm.py         # 模型4：生命周期评估（LCA）与关键路径法（CPM）
├── 03_Data/                 # 数据文件（原始数据源、预处理后数据）
│   ├── Processed_Data/      # 预处理后数据（标准化/归一化，可直接用于模型输入）
│   │   ├── Environmental & Lifecycle (Problem 4) – Qualitative Summary (as CSV for reference).csv # 问题4环境与生命周期定性汇总数据
│   │   ├── Problem 1 Cost-Schedule Optimization.csv # 问题1成本-进度优化输入数据
│   │   ├── Problem 2 Risk & Reliability.csv         # 问题2风险与可靠性分析数据
│   │   ├── Problem 3 Water Resupply (EOQ Model).csv # 问题3水资源补给EOQ模型数据
│   │   ├── Problem 5 Phased Hybrid Strategy (Recommended Roadmap).csv # 问题5分阶段混合战略路线图数据
│   │   └── Project Basics & General Parameters.csv  # 项目基础通用参数（如运输成本、容量、故障率等）
│   └── Raw_Data/            # 原始数据源（NASA/IAA公开报告、行业文献）
│       ├── 472Edwards.pdf   # 原始参考文献1（航天运输成本/故障率相关）
│       ├── 521Edwards.pdf   # 原始参考文献2（月球基地物资补给相关）
│       └── Space-Elevators-2014-Fall.pdf # 原始参考文献3（空间电梯技术参数相关）
├── 04_Model/                # 模型相关文档（模型说明、参数配置、结果解读）
│   └── Model_Doc.md         # 模型文档（算法原理、参数说明、求解流程、结果解释）
└── README.md                # 仓库使用说明（环境配置、运行流程、目录解读）
```

### 目录补充说明
**01_Paper**：聚焦参赛论文交付物，Paper_Source 目录留存论文撰写的原始素材，便于后续复盘或修改；

**02_Code**：代码按 4 个核心模型维度拆分，文件名直接体现模型功能，无冗余通用模块，贴合实际参赛代码交付的精简风格；

**03_Data**：
    Raw_Data 存放 NASA/IAA 等权威来源的原始 PDF 文献，确保数据溯源可核验；
    Processed_Data 按问题维度拆分 CSV 文件，文件名清晰对应各问题的建模数据，可直接加载至对应模型代码；
    
**04_Model**：通过Model_Doc.md统一管理模型说明文档，替代零散的模型文件，适配实际参赛的轻量化交付需求。


## 二、赛题链接
[2026 MCM/ICM 官方赛题地址](https://www.comap.com/undergraduate/contests/mcm/)  
**赛题核心任务**：为2050年10万人月球基地，设计1亿吨物资的地月运输方案，平衡时间、成本、风险、环境四大目标，对比火箭与太空电梯两种运输模式的优化组合。

## 三、核心模型与方法
本项目构建了4个递进式模型，形成完整的HTOM-LB框架：
### 1. 模型I：多目标混合运输优化模型
- **目标**：最小化项目工期（T）和净现值成本（NPV）
- **方法**：NSGA-II算法求解Pareto前沿，结合JIT现金流平滑策略
- **关键结果**：混合方案（电梯运输6.5×10⁷吨，火箭运输剩余）为最优拐点，工期162.9年，NPV 1.49万亿美元

### 2. 模型II：随机风险量化模型
- **目标**：评估设备故障（火箭发射失败、电梯停机）对方案鲁棒性的影响
- **方法**：500次蒙特卡洛模拟，引入沉没成本与停机时间惩罚机制
- **关键结果**：混合方案鲁棒性最强，100%按期完成率，100%预算合规率

### 3. 模型III：水资源补给EOQ优化模型
- **目标**：最小化月球基地年度供水总成本（运输+订货+库存）
- **方法**：改进型经济订货量（EOQ）模型，考虑容量约束
- **关键结果**：年需补水18.25万吨，最优补货周期11.7天，单次补货5850吨（优先用太空电梯）

### 4. 模型IV：LCA+CPM全生命周期动态模型
- **目标**：融入环境影响与工程刚性约束
- **方法**：生命周期评估（LCA，区分建造期/运行期碳排放）、关键路径法（CPM，分阶段运输）
- **关键结果**：分阶段策略（2050-2065火箭主导，2065后电梯主导），总工期80年，NPV 0.70万亿美元

## 四、运行环境与依赖
### 编程语言
Python 3.9+（核心代码均基于Python实现，无其他语言依赖）

### 核心依赖库
请进入`02_Code`文件夹，执行`pip install -r requirements.txt`一键安装：Please enter the `02_Code` folder and execute `pip install -r requirements.txt` to install all the required packages with one click.
    pymoo==0.6.1 # NSGA-II 多目标优化
    numpy==1.24.3 # 数值计算与向量化模拟
    scipy==1.10.1 # 优化算法与统计分析
    matplotlib==3.7.1 # 基础可视化
    seaborn==0.12.2 # 高级可视化（风险 S 曲线、小提琴图）
    pandas==2.0.3 # 数据处理与表格输出


## 五、代码运行步骤
1. 克隆本仓库到本地：
   ```bash
   git clone https://github.com/Noothe/MCM-ICM-2026-B-Team2619453.git
2. 安装依赖（需提前安装 Python 3.9+）：
    ```bash
    cd MCM-ICM-2026-B-Team2619453/02_Code
    pip install -r requirements.txt
3. 运行核心模型（按以下顺序，结果自动保存到04_Model/Optimization_Results）：
    运行model_1_multi_objective.py：得到 Pareto 前沿与三大场景方案
    运行model_2_stochastic_risk.py：执行蒙特卡洛模拟，输出风险评估结果
    运行model_3_eoq_water.py：求解最优供水补给策略
    运行model_4_lca_cpm.py：得到分阶段动态优化方案

## 六、关键结果速览
    方案类型	    工期	        NPV（万亿美元）	    核心特点
    紧急部署（A）	55 年	        1.52	            火箭主导，速度优先
    商业运营（B）	186.2 年	    0.70	            电梯主导，成本最优
    平衡发展（C）	80 年	        0.70	            分阶段混合，综合最优（推荐）
    水资源补给	    -	            105 亿美元 / 年	    11.7 天补货周期，5850 吨 / 次

## 七、声明
    本仓库为2026 年 MCM B 题参赛学习成果，仅用于学术交流、技术分享和个人简历展示；
    严禁将本仓库内容用于商业用途，严禁抄袭、篡改后提交至任何竞赛或学术平台；
    数据来源均来自公开权威文档（NASA 报告、IAA 研究、学术论文），模型代码为团队原创（AI 辅助构建并人工验证）。

## 八、联系方式
    GitHub：@Noothe
    邮箱：sjj356@foxmail.com
