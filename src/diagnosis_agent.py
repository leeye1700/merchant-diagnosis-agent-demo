"""
商家经营诊断 Agent 命令行 Demo
=============================================
这个脚本做一个最简单的“商家经营诊断 Agent”演示：
1. 先内置一份本店经营数据和一份同商圈同品类基准数据
2. 把这两份数据发给 DeepSeek 大模型
3. 让大模型基于规则生成一份结构化的经营诊断报告

使用说明：
- 先把脚本开头的 DeepSeek API Key 填好
- 再用你上一级目录的虚拟环境运行这个脚本
"""

import os
import sys
from pathlib import Path
from typing import Dict, Any

from dotenv import load_dotenv
from openai import OpenAI

# 让脚本在终端里正常输出中文，避免编码报错
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8")

# ============================================================
# 1. 配置变量：从 .env 文件读取 DeepSeek 配置
# ============================================================
# 这里会去项目根目录下的 .env 文件读取配置。
# 你现在的 .env 里实际使用的变量名是：API_KEY、BASE_URL、MODEL
ENV_PATH = Path(__file__).resolve().parents[1] / ".env"
load_dotenv(dotenv_path=ENV_PATH)

DEEPSEEK_API_KEY = os.getenv("API_KEY", "")
DEEPSEEK_BASE_URL = os.getenv("BASE_URL", "https://api.deepseek.com")
DEEPSEEK_MODEL = os.getenv("MODEL", "deepseek-chat")
USE_MOCK = os.getenv("USE_MOCK", "true").strip().lower() == "true"


# ============================================================
# 2. 模拟数据：本店数据和同商圈基准数据
# ============================================================
# 这里是“本店”的经营数据。
# 每个数值字段都同时包含“近30天当前值”和“环比变化幅度”。
# 这样大模型可以同时判断“现在是不是差”以及“是不是在变差”。
SHOP_DATA: Dict[str, Any] = {
    "shop_name": "某火锅店",
    "city": "深圳",
    "business_type": "火锅",
    "exposure": {
        "current_value": 3200,
        "change_rate": -0.40,
        "unit": "次"
    },
    "conversion_rate": {
        "current_value": 0.035,
        "change_rate": -0.12,
        "unit": "转化率"
    },
    "rating": {
        "current_value": 4.6,
        "change_rate": -0.02,
        "unit": "分"
    },
    "review_count": {
        "current_value": 118,
        "change_rate": -0.18,
        "unit": "条"
    },
    "traffic_cost": {
        "current_value": 1800,
        "change_rate": -0.35,
        "unit": "元"
    },
    "recent_negative_keywords": ["味道一般", "服务慢", "排队久"],
    "image_count": {
        "current_value": 8,
        "change_rate": -0.33,
        "unit": "张"
    },
    "image_quality": "一般",
    "avg_price": 98,
    "store_info_complete": {
        "business_hours": False,
        "address": True,
        "phone": False
    },
    "active_promotion": False,
    "is_in_new_store_support_period": False,
}

# 这里是“同商圈同品类”的基准数据。
# 目的是让模型拿本店和平均水平做横向对比。
BENCHMARK_DATA: Dict[str, Any] = {
    "exposure": {
        "current_value": 5200,
        "unit": "次"
    },
    "conversion_rate": {
        "current_value": 0.055,
        "unit": "转化率"
    },
    "rating": {
        "current_value": 4.5,
        "unit": "分"
    },
    "review_count": {
        "current_value": 220,
        "unit": "条"
    },
    "traffic_cost": {
        "current_value": 3000,
        "unit": "元"
    },
    "image_count": {
        "current_value": 16,
        "unit": "张"
    },
    "image_quality": "较好",
    "avg_price": 95,
    "store_info_complete": {
        "business_hours": True,
        "address": True,
        "phone": True
    },
    "active_promotion": True,
    "is_in_new_store_support_period": True,
}


# ============================================================
# 3. 模块：把数据组织成给大模型的提示词
# ============================================================
# 这个函数负责把本店数据和基准数据整理成一段清晰的 prompt，
# 让大模型知道它要分析什么、按什么规则输出。
def build_prompt(shop_data: Dict[str, Any], benchmark_data: Dict[str, Any]) -> str:
    return f"""
你是一位商家经营诊断助手。
请基于以下本店经营数据和同商圈同品类基准数据，生成一份面向商家可执行的经营诊断报告。

诊断特征框架：
第一层·特征清单：
- 曝光下滑，仅从以下特征中归因：投流消耗变化、是否已过新店流量扶持期、图片数量与质量、店铺信息完整度、是否有进行中活动、评分变化。
- 转化率偏低，仅从以下特征中归因：评分与评价数、近期差评关键词、图片数量与质量、人均价格与基准的偏离、店铺信息完整度、是否有进行中活动。

第二层·数据使用规则：
- 曝光下滑块：只允许使用本店数据中的 change_rate（环比变化）和状态型字段（如扶持期结束、活动关闭、信息缺失）做归因，禁止引用商圈基准数据的任何数值，禁止出现“低于基准”“对比商圈”“恢复到基准水平”等表述，优化建议必须以“恢复到本店此前水平”为目标。
- 转化率偏低块：只允许使用本店当前值与商圈基准的横向对比做归因，禁止使用环比变化作为主要依据。

第三层·越界禁止：
- 每个指标块只能使用自己清单内的特征。
- 差评关键词只在转化率偏低的清单里，不能出现在曝光下滑块中。
- 明确要求：只能从上述框架内的特征归因，不能引入框架外的因素；框架内特征若不满足纳入门槛，照常排除。

要求如下：
1. 只诊断“明显负向差距”的原因型因素，不要把正常、接近平均或被诊断的指标本身写进结论。
2. 绝对禁止把“曝光量低于基准”“转化率低于基准”“曝光下滑”“转化率偏低”这类现象表述当作因素名称。必须改写为导致指标变差的原因，例如“图片数量与质量不足”“店铺信息不完整”“未开启促销活动”“近期差评集中”。
3. 数值型指标相对基准差距超过10%时，才纳入结论；状态型指标如信息不完整、未开启活动、未处于新店扶持期等，若存在缺失或关闭，也纳入结论。
4. 评分这类与均值基本持平的因素，不得出现在结论里。
5. 每个纳入的因素必须引用具体数据作为判断依据。
6. 按影响程度排序，最重要的放前面。
7. 每个因素要给两层建议：先给“引导商家确认问题是否存在”的核对动作，再给“确认后的优化动作”。建议要具体。
8. 同一指标内部，如果多个因素都指向相同优化动作（例如都在说“优化图片”），请合并为一条，不要重复给建议。
9. 对于商家不可控的外部因素（如竞对处于新店扶持期），允许作为归因参考，但必须在事项前标注“【外部因素】”，并且不要给出不相关的商家优化建议，只能作为背景说明或归因参考。
10. 同一优化动作如果同时影响两个指标，必须只出现在“置顶跨指标合并项”中，且在曝光下滑和转化率偏低两个指标块中不得重复出现。
11. 一个因素要进入“置顶跨指标合并项”，必须同时满足两个条件：一是在动态视角下，本店自身存在恶化或缺失（有 change_rate 数据或状态型缺失）；二是在静态视角下，与基准存在差距。若某因素只有静态数据、无动态维度数据，则不进入置顶区，只放入其静态归因对应的指标块。严禁在没有动态数据时编造“环比无变化但处于低水平”这类表述，数据里没有的维度就不写。
12. 置顶跨指标合并项中的“数据依据”必须分成两段：动态视角依据（本店自身变化/状态）和静态视角依据（与基准差距）。
13. 诊断分成两个指标块：曝光下滑、转化率偏低。
14. 输出格式请严格按照下面结构，并且尽量简洁、直接，避免冗长解释：

总体结论：三句话以内，直接总结问题和优先级。

置顶跨指标合并项：
- 事项：...
  数据依据：...
  核对动作：...
  优化建议：...

曝光下滑：
- 事项：...
  数据依据：...
  核对动作：...
  优化建议：...

转化率偏低：
- 事项：...
  数据依据：...
  核对动作：...
  优化建议：...

输出要求：
- 每段内容控制在 3-5 行内，避免长篇展开。
- 只保留最关键的证据、动作和建议。
- 不要输出“同上”“已在上方说明”等兜底式文字。
- 如果某项不满足门槛，直接不写。

本店数据（含当前值与环比变化，环比仅用于曝光下滑的动态分析）：
{shop_data}

同商圈同品类基准数据（仅用于转化率偏低的静态对比，不能出现在曝光下滑块中）：
{benchmark_data}
"""


# ============================================================
# 4. 模块：调用 DeepSeek 生成诊断报告
# ============================================================
# 这个函数负责把 prompt 发给 DeepSeek，让模型帮我们生成报告。
# 如果开启了 mock 模式，或者没有填写 Key，就直接返回一段写死的示例报告。
def generate_diagnosis_report(prompt: str) -> str:
    if USE_MOCK or not DEEPSEEK_API_KEY:
        return """总体结论：这家火锅店当前的核心问题是曝光下滑和转化率偏低，主要来自投流缩减、图片更新不足、店铺信息缺失以及近期差评集中。建议优先恢复投放节奏、补齐店铺展示内容，并处理口碑问题。

置顶跨指标合并项：
- 事项：图片数量与质量不足
  数据依据：动态视角：本店图片数从近期水平下降33%至8张，且质量为“一般”；静态视角：商圈基准为16张且质量较好，差距明显。
  核对动作：检查店铺相册里是否有足够的高清菜品图、环境图和门头图。
  优化建议：补充至少8张高清图片，重点拍摄招牌菜、环境和门头，替换模糊或重复图片。

曝光下滑：
- 事项：投流消耗大幅下降
  数据依据：本店投流消耗环比下降35%至1800元，直接影响曝光量环比下降40%。
  核对动作：检查投放后台是否因预算减少或计划暂停导致消耗骤降。
  优化建议：恢复投流预算至此前水平，并重点覆盖晚餐和周末高峰时段。

- 事项：未开启促销活动
  数据依据：本店当前无进行中活动，且店铺信息、活动状态都在本店自身动态层面存在缺失。
  核对动作：确认后台活动列表是否已关闭或未设置。
  优化建议：立即开启一个短期促销活动，如满100减10或新客立减，提升曝光吸引力。

转化率偏低：
- 事项：近期差评集中
  数据依据：本店近期差评关键词为“味道一般”“服务慢”“排队久”，而评价数也较少，直接拉低下单信心。
  核对动作：查看近30天差评详情，确认问题是否集中在特定菜品或时段。
  优化建议：针对服务慢和排队久问题优化高峰时段人手，针对味道一般的评价及时回复并调整口味。

- 事项：店铺信息不完整
  数据依据：本店缺少营业时间和联系电话，静态上低于商圈基准店铺信息完整度。
  核对动作：检查店铺后台“基础信息”模块，确认营业时间和电话是否为空。
  优化建议：补全营业时间和真实联系电话，增强顾客信任感。"""

    client = OpenAI(api_key=DEEPSEEK_API_KEY, base_url=DEEPSEEK_BASE_URL)

    response = client.chat.completions.create(
        model=DEEPSEEK_MODEL,
        messages=[
            {"role": "system", "content": "你是一个面向商家可执行的经营诊断助手。"},
            {"role": "user", "content": prompt},
        ],
        temperature=0.7,
        max_tokens=1600,
    )

    return response.choices[0].message.content.strip()


# ============================================================
# 5. 主流程：串联整个 demo
# ============================================================
# 这个函数负责把“准备数据、发给模型、打印结果”连起来，
# 对不熟代码的人来说，它就是整个程序的总控台。
def main() -> None:
    print("=" * 60)
    print("商家经营诊断 Agent Demo")
    print("=" * 60)

    if USE_MOCK:
        print("当前模式：mock 模式（不会调用真实 DeepSeek API）")
    elif DEEPSEEK_API_KEY:
        print("当前模式：真实调用模式（将调用 DeepSeek API）")
    else:
        print("当前模式：mock 模式（未读取到 DeepSeek API Key）")

    prompt = build_prompt(SHOP_DATA, BENCHMARK_DATA)
    report = generate_diagnosis_report(prompt)

    print(report)
    print("=" * 60)


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        print(f"运行出错：{e}")
        print("请检查：")
        print("1. 是否已经把 DeepSeek Key 填入脚本开头")
        print("2. 是否已经安装依赖：请在虚拟环境中执行 pip install -r requirements.txt")
