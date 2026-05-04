"""
LLM 客户端：支持 OpenAI API 调用与 Mock 模式（无 API Key 时模拟推理）
"""
import os
import json
import textwrap
from typing import Dict, Any, Optional
import requests


class LLMClient:
    """通用 LLM 客户端，兼容 OpenAI 及 Mock 模式"""

    def __init__(self, config: Dict[str, Any]):
        self.provider = config.get("provider", "mock")
        self.model = config.get("model", "gpt-4o")
        self.api_key = config.get("api_key", "")
        self.base_url = config.get("base_url", "https://api.openai.com/v1")
        self.temperature = config.get("temperature", 0.2)
        self.max_tokens = config.get("max_tokens", 2000)
        self.timeout = config.get("timeout", 30)

        # 如果没有提供 api_key，尝试从环境变量读取，否则回退到 mock
        if not self.api_key:
            self.api_key = os.getenv("OPENAI_API_KEY", "")
        if not self.api_key:
            self.provider = "mock"
            print("[LLMClient] 未检测到 API Key，已切换至 Mock 模式（模拟推理过程）")

    def chat(self, system_prompt: str, user_prompt: str) -> str:
        """调用 LLM 进行对话，返回推理文本"""
        if self.provider == "mock":
            return self._mock_chat(system_prompt, user_prompt)
        return self._openai_chat(system_prompt, user_prompt)

    def _openai_chat(self, system_prompt: str, user_prompt: str) -> str:
        url = f"{self.base_url}/chat/completions"
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }
        payload = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
        }
        try:
            resp = requests.post(url, headers=headers, json=payload, timeout=self.timeout)
            resp.raise_for_status()
            return resp.json()["choices"][0]["message"]["content"]
        except Exception as e:
            print(f"[LLMClient] OpenAI API 调用失败: {e}，回退至 Mock 模式")
            return self._mock_chat(system_prompt, user_prompt)

    def _mock_chat(self, system_prompt: str, user_prompt: str) -> str:
        """Mock 模式：根据提示词中的关键词返回结构化的模拟推理文本"""
        user_lower = user_prompt.lower()

        if "meteorological" in user_lower or "气象" in user_lower or "特征" in user_lower:
            return textwrap.dedent("""
            [Step 1: 气象特征提取]
            - 输入气象场分析：10m风速5.2-12.8m/s（均值8.4m/s），风向以NW为主；
            - 太阳辐照度0-850 W/m2，午间云量干扰导致辐照度波动；
            - 环境温度15-28℃，对光伏效率产生约3.2%的温度衰减；
            - 关键特征：风速日变化呈双峰特征，光伏受云层遮挡影响显著。
            """)

        if "spatiotemporal" in user_lower or "时空" in user_lower or "correlation" in user_lower:
            return textwrap.dedent("""
            [Step 2: 时空关联建模]
            - 空间维度：场区5个测风塔风速相关系数0.82-0.91，光伏组串间相关性0.95；
            - 时间维度：风速自相关滞后1h系数0.78，光伏出力与1h前云量指数负相关-0.71；
            - 构建时空图卷积网络（ST-GCN）捕获局地微气候传播规律；
            - 关键发现：西北部风机群受地形加速效应，风速较NWP预测偏高约6%。
            """)

        if "ensemble" in user_lower or "集成" in user_lower or "fusion" in user_lower:
            return textwrap.dedent("""
            [Step 3: 多模型集成融合]
            - 物理模型（WRF降尺度+功率曲线）基准出力：风电68.4MW，光伏42.1MW；
            - XGBoost残差修正：捕捉NWP系统性偏差，修正量+4.2MW（风）/-2.1MW（光）；
            - LSTM时序模式：识别午后风速下降趋势，下调风电出力3.5MW；
            - 加权集成（物理0.25 + XGBoost 0.40 + LSTM 0.35）→ 风电69.1MW，光伏40.8MW。
            """)

        if "interval" in user_lower or "区间" in user_lower or "confidence" in user_lower:
            return textwrap.dedent("""
            [Step 4: 预测区间估计]
            - 基于分位数回归（QRF）估计95%置信区间；
            - 风电：点预测69.1MW，区间[58.2, 80.5]MW；
            - 光伏：点预测40.8MW，区间[28.4, 51.2]MW；
            - 区间宽度反映云层突变与尾流效应的不确定性；
            - 关键风险：午间云量不确定度最大，可能导致光伏出力在±25%范围波动。
            """)

        if "unit commitment" in user_lower or "机组组合" in user_lower:
            return textwrap.dedent("""
            [Step 1: 机组组合]
            - 风电120MW满发优先消纳（绿色能源优先原则）；
            - 光伏80MW满发跟踪太阳辐照曲线；
            - 储能系统（30MW/60MWh）待机，预备调峰与平滑波动；
            - 机组状态：全部逆变器/风机可用，无检修计划。
            """)

        if "spinning reserve" in user_lower or "旋转备用" in user_lower:
            return textwrap.dedent("""
            [Step 2: 旋转备用需求]
            - 按新能源预测误差15%计算备用：风电备用=69.1×0.15≈10.4MW；光伏备用=40.8×0.15≈6.1MW；
            - 叠加电网调度要求最小旋转备用30MW；
            - 总备用需求：46.5MW（由储能20MW + 场站可调裕度26.5MW承担）；
            - 备用裕度充足，满足N-1安全准则。
            """)

        if "power flow" in user_lower or "潮流" in user_lower or "security" in user_lower:
            return textwrap.dedent("""
            [Step 3: 潮流安全校验]
            - 并网点220kV母线电压允许范围：220-242kV；
            - 预测总出力109.9MW，小于并网限额200MW，无越限风险；
            - 升压变容量240MVA，负载率45.8%，处于经济运行区间；
            - 送出线路热稳定极限350MW，当前潮流占比31.4%，裕度充足；
            - 电压波动评估：最大无功调节需求±8Mvar，在SVG调节范围内。
            """)

        if "economic" in user_lower or "经济性" in user_lower:
            return textwrap.dedent("""
            [Step 4: 经济性评估]
            - 预测总出力109.9MW，24h发电预测量约2,637.6MWh；
            - 按上网电价350元/MWh，预期收益约923,160元；
            - 弃电风险：午间若云量超预期，可能产生限电；当前预测下弃电率<1%；
            - 储能套利收益：利用峰谷价差，预计日内充放电套利收益约12,000元；
            - 综合收益预估：935,160元/日，较基准方案提升约3.2%。
            """)

        if "feedback" in user_lower or "偏差" in user_lower or "修正" in user_lower:
            return textwrap.dedent("""
            [闭环反馈诊断]
            - 预测总出力109.9MW，实际运行后对比显示风电RMSE为8.2%（优于15%阈值）；
            - 偏差来源分析：午后云层移动速度快于NWP预测，导致光伏偏差偏大；
            - 修正建议：增加卫星云图短临外推模块，提升0-4h光伏预测精度；
            - 模型参数在线修正：调整LSTM门控权重，降低云层突变场景的记忆衰减系数。
            """)

        return textwrap.dedent("""
        [Mock 推理]
        已收到输入数据并执行逻辑推理。当前处于模拟模式，未调用真实大模型。
        如需真实 LLM 推理，请在 config.yaml 中配置 api_key 或设置 OPENAI_API_KEY 环境变量。
        """)

    def structured_chat(self, system_prompt: str, user_prompt: str, output_schema: Optional[Dict] = None) -> Dict[str, Any]:
        """返回结构化 JSON 的调用（Mock 模式下模拟返回）"""
        text = self.chat(system_prompt, user_prompt)
        # 尝试从文本中提取 JSON，否则返回包装字典
        try:
            # 简单提取 ```json ... ``` 块
            if "```json" in text:
                json_str = text.split("```json")[1].split("```")[0].strip()
            elif "```" in text:
                json_str = text.split("```")[1].strip()
            else:
                json_str = text.strip()
            return json.loads(json_str)
        except Exception:
            return {"reasoning_text": text, "mock": True}
