# 商家经营诊断 Agent Demo

一个基于大模型的商家经营诊断工具:输入门店经营数据和同商圈基准数据,自动识别经营异常、归因分析,并输出可执行的诊断报告。

这是为高德本地生活商家成长方向面试准备的实操demo,针对一个虚拟场景(某火锅店曝光下滑40%、转化率低于商圈均值)完整走了一遍从业务拆解到测试验收的流程。

## 工作流

整个诊断流程分四层:

1. **数据构建层**:mock了本店经营数据(曝光、转化率、评分、图片质量等)和同商圈同品类的基准数据
2. **规则层**:约束不同问题场景该分析哪些特征——例如曝光下滑只看本店自身的环比变化和状态型缺失(不能引用基准对比),转化率偏低只看和基准的横向对比;同时过滤掉与基准基本持平的项,避免噪音进入结论
3. **大模型分析层**:把本店数据和规则约束一起交给大模型,在框架内做归因分析
4. **输出层**:按照预先定义的结构,输出总体结论、跨指标合并项、以及分指标的诊断——每条包含数据依据、待商家核对的事实、以及优化建议

## 快速体验(无需配置API Key)

本项目内置 mock 模式,不需要任何 API Key 就能体验完整流程,输出内置的示例诊断报告。

```bash
# 1. 克隆仓库
git clone https://github.com/leeye1700/merchant-diagnosis-agent-demo.git
cd merchant-diagnosis-agent-demo

# 2. 安装依赖
pip install -r requirements.txt

# 3. 复制配置文件(mock模式下无需填写真实Key)
cp .env.example .env

# 4. 运行
python src/diagnosis_agent.py
```

默认 `USE_MOCK=true`,会直接返回示例诊断报告,方便快速查看效果。

## 使用真实模型调用

如果想接入真实的大模型(目前支持 DeepSeek / 通义千问 / OpenAI,见 `.env.example` 里的方案说明):

1. 打开 `.env` 文件
2. 把 `USE_MOCK` 改为 `false`
3. 把 `API_KEY` 换成你自己的真实密钥,并按需修改 `BASE_URL` 和 `MODEL`
4. 重新运行 `python src/diagnosis_agent.py`

## 项目结构
├── src/
│   └── diagnosis_agent.py   # 诊断 Agent 主逻辑
├── .env.example              # 配置模板(不含真实密钥)
├── requirements.txt          # 依赖列表

## 说明

这个 demo 是一天内独立搭建完成的,工程实现比较简单(数据为mock、暂未接入真实数据源),重点在于验证业务拆解逻辑、规则与大模型的分工方式、以及诊断结果的产品化呈现方式。