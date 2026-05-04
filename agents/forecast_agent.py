"""
功率预测 Agent：基于长链推理（Chain-of-Thought）进行多步功率预测
"""
from typing import Dict, Any
import pandas as pd
import numpy as np
from utils.llm_client import LLMClient
from models.prediction_models import PhysicalModel, DataDrivenModel


class ForecastAgent:
    """功率预测 Agent（核心长链推理）"""

    def __init__(self, config: Dict[str, Any], llm_client: LLMClient):
        self.config = config
        self.llm = llm_client
        self.enabled = config.get('enabled', True)
        self.steps = config.get('chain_of_thought_steps', [])
        self.physical = None
        self.data_driven = None

    def run(self, df: pd.DataFrame, weather_result: Dict[str, Any],
            station_config: Dict[str, Any], model_config: Dict[str, Any]) -> Dict[str, Any]:
        print('\n[ForecastAgent] ========== 启动功率预测 Agent（长链推理） ==========')

        result = {
            'chain_steps': [],
            'point_forecast_mw': None,
            'forecast_series': None,
            'prediction_interval': None,
        }

        # Step 1: 物理模型基线
        self.physical = PhysicalModel(model_config['physical'])
        df_phys = self.physical.predict(df, station_config)
        result['chain_steps'].append({
            'step': 'physical_baseline',
            'description': '基于WRF降尺度与设备功率曲线生成物理基线出力',
            'avg_wind_power': float(df_phys['wind_power_physical'].mean()),
            'avg_solar_power': float(df_phys['solar_power_physical'].mean()),
        })

        # Step 2: 数据驱动集成
        self.data_driven = DataDrivenModel(model_config['data_driven'])
        df_ens = self.data_driven.predict(df, df_phys)
        result['chain_steps'].append({
            'step': 'ensemble_fusion',
            'description': 'XGBoost + LSTM + Physical 加权集成',
            'weights': model_config['data_driven']['ensemble_weights'],
            'avg_total_power': float(df_ens['total_power_ensemble'].mean()),
        })

        # Step 3: 预测区间估计
        lower, upper = self.data_driven.prediction_interval(
            df_ens, confidence=model_config['data_driven']['confidence_level']
        )
        df_ens['power_lower'] = lower
        df_ens['power_upper'] = upper
        result['prediction_interval'] = {
            'lower_mw': float(lower.mean()),
            'upper_mw': float(upper.mean()),
        }
        result['chain_steps'].append({
            'step': 'interval_estimation',
            'description': '基于分位数回归估计95%置信区间',
            'avg_interval_width': float((upper - lower).mean()),
        })

        # Step 4: LLM 长链推理诊断（模拟专家思维链）
        reasoning_prompt = (
            f"请对以下功率预测结果执行长链推理诊断：\n"
            f"- 物理模型平均出力: {result['chain_steps'][0]['avg_wind_power']:.1f} MW(风) + "
            f"{result['chain_steps'][0]['avg_solar_power']:.1f} MW(光)\n"
            f"- 集成模型平均出力: {result['chain_steps'][1]['avg_total_power']:.1f} MW\n"
            f"- 预测区间半宽: {result['chain_steps'][2]['avg_interval_width']:.1f} MW\n"
            f"请依次输出：气象特征提取、时空关联建模、多模型集成融合、预测区间估计四个步骤的专家分析。"
        )
        llm_reasoning = self.llm.chat(
            system_prompt='你是一位新能源功率预测专家，擅长多模型集成与不确定性量化。请用中文输出长链推理过程。',
            user_prompt=reasoning_prompt
        )
        result['llm_chain_of_thought'] = llm_reasoning

        result['forecast_series'] = df_ens
        result['point_forecast_mw'] = float(df_ens['total_power_ensemble'].sum() * 0.25)

        print(f"[ForecastAgent] 集成平均出力: {result['chain_steps'][1]['avg_total_power']:.1f} MW")
        print(f"[ForecastAgent] 预测区间(95%): [{result['prediction_interval']['lower_mw']:.1f}, {result['prediction_interval']['upper_mw']:.1f}] MW")
        print('[ForecastAgent] ========== 功率预测完成 ==========')
        return result
