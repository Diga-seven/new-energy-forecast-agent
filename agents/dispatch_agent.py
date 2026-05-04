"""
调度优化 Agent：基于长链推理生成日前/实时调度建议
"""
from typing import Dict, Any
import pandas as pd
import numpy as np
from utils.llm_client import LLMClient


class DispatchAgent:
    """调度优化 Agent（长链推理）"""

    def __init__(self, config: Dict[str, Any], llm_client: LLMClient):
        self.config = config
        self.llm = llm_client
        self.enabled = config.get('enabled', True)
        self.steps = config.get('chain_of_thought_steps', [])

    def run(self, forecast_result: Dict[str, Any], dispatch_config: Dict[str, Any]) -> Dict[str, Any]:
        print('\n[DispatchAgent] ========== 启动调度优化 Agent（长链推理） ==========')

        df = forecast_result['forecast_series']
        grid_limit = dispatch_config['grid_limit_mw']
        reserve_min = dispatch_config['min_spinning_reserve_mw']
        price = dispatch_config['electricity_price_yuan_per_mwh']
        penalty = dispatch_config['curtailment_penalty_yuan_per_mwh']

        result = {
            'dispatch_plan': {},
            'safety_check': {},
            'economics': {},
            'llm_reasoning': '',
        }

        # Step 1: 机组组合（风光优先消纳）
        total_power = df['total_power_ensemble'].values
        wind_power = df['wind_power_ensemble'].values
        solar_power = df['solar_power_ensemble'].values

        # 考虑弃电：若预测出力 > 并网限额
        planned_power = np.clip(total_power, 0, grid_limit)
        curtailment = total_power - planned_power
        
        result['dispatch_plan'] = {
            'grid_limit_mw': grid_limit,
            'planned_avg_power_mw': float(planned_power.mean()),
            'planned_max_power_mw': float(planned_power.max()),
            'curtailment_mwh': float(curtailment.sum() * 0.25),  # 简化为15min积分
            'wind_priority': True,
            'solar_priority': True,
        }

        # Step 2: 旋转备用计算
        forecast_uncertainty = 0.15
        reserve_required = planned_power.mean() * forecast_uncertainty + reserve_min
        reserve_available = grid_limit - planned_power.mean()
        result['safety_check'] = {
            'reserve_required_mw': float(reserve_required),
            'reserve_available_mw': float(reserve_available),
            'reserve_satisfied': reserve_available >= reserve_required,
            'thermal_limit_satisfied': float(planned_power.max()) <= grid_limit,
        }

        # Step 3: 经济性评估
        total_generation_mwh = float(planned_power.sum() * 0.25)
        revenue = total_generation_mwh * price
        curtailment_cost = float(curtailment.sum() * 0.25) * penalty
        net_revenue = revenue - curtailment_cost
        result['economics'] = {
            'total_generation_mwh': total_generation_mwh,
            'revenue_yuan': revenue,
            'curtailment_cost_yuan': curtailment_cost,
            'net_revenue_yuan': net_revenue,
        }

        # Step 4: LLM 长链推理调度决策
        reasoning_prompt = (
            f"请作为电网调度专家，基于以下信息执行调度长链推理：\n"
            f"- 预测平均总出力: {planned_power.mean():.1f} MW\n"
            f"- 并网限额: {grid_limit} MW\n"
            f"- 旋转备用需求: {reserve_required:.1f} MW\n"
            f"- 旋转备用可用: {reserve_available:.1f} MW\n"
            f"- 预期收益: {net_revenue:.0f} 元\n"
            f"请依次输出：机组组合、旋转备用计算、潮流安全校验、经济性评估四个步骤的分析过程。"
        )
        llm_reasoning = self.llm.chat(
            system_prompt='你是一位电网调度专家，擅长新能源场站优化调度与安全校核。请用中文输出长链推理过程。',
            user_prompt=reasoning_prompt
        )
        result['llm_reasoning'] = llm_reasoning

        print(f"[DispatchAgent] 计划平均出力: {result['dispatch_plan']['planned_avg_power_mw']:.1f} MW")
        print(f"[DispatchAgent] 备用裕度: {result['safety_check']['reserve_available_mw']:.1f} MW")
        print(f"[DispatchAgent] 预期净收益: {result['economics']['net_revenue_yuan']:,.0f} 元")
        print('[DispatchAgent] ========== 调度优化完成 ==========')
        return result
