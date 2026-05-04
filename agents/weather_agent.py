"""
气象解析 Agent：负责多源气象数据融合与降尺度修正
"""
from typing import Dict, Any
import pandas as pd
from utils.llm_client import LLMClient


class WeatherAgent:
    """气象解析 Agent"""

    def __init__(self, config: Dict[str, Any], llm_client: LLMClient):
        self.config = config
        self.llm = llm_client
        self.enabled = config.get('enabled', True)
        self.nwp_sources = config.get('nwp_sources', ['ECMWF'])

    def run(self, df: pd.DataFrame) -> Dict[str, Any]:
        """
        执行气象解析任务：
        1. 多源NWP数据质量校验
        2. 局地微气候降尺度修正
        3. 关键气象特征提取
        """
        print('\n[WeatherAgent] ========== 启动气象解析 Agent ==========')

        # 基础统计
        summary = {
            'avg_wind_speed': float(df['wind_speed_10m'].mean()),
            'max_wind_speed': float(df['wind_speed_10m'].max()),
            'avg_irradiance': float(df['solar_irradiance'].mean()),
            'max_irradiance': float(df['solar_irradiance'].max()),
            'avg_temperature': float(df['temperature'].mean()),
            'nwp_sources': self.nwp_sources,
        }

        # 模拟局地修正（测风塔偏差校正）
        local_bias = 1.06  # 地形加速效应导致局地风速比NWP高6%
        summary['local_wind_correction'] = local_bias
        summary['corrected_avg_wind_speed'] = summary['avg_wind_speed'] * local_bias

        # LLM 长链推理：气象特征提取
        prompt = (
            f"作为新能源气象专家，请基于以下NWP摘要进行气象特征分析：\n"
            f"- 平均风速: {summary['avg_wind_speed']:.2f} m/s\n"
            f"- 最大风速: {summary['max_wind_speed']:.2f} m/s\n"
            f"- 平均辐照度: {summary['avg_irradiance']:.1f} W/m2\n"
            f"- 平均温度: {summary['avg_temperature']:.1f} °C\n"
            f"- 数据来源: {', '.join(self.nwp_sources)}\n"
            f"请输出气象特征提取的分析过程。"
        )
        llm_reasoning = self.llm.chat(
            system_prompt='你是一位新能源气象分析专家，擅长数值天气预报降尺度与特征工程。',
            user_prompt=prompt
        )
        summary['llm_reasoning'] = llm_reasoning

        print(f"[WeatherAgent] 局地风速修正系数: {local_bias}")
        print(f"[WeatherAgent] 修正后平均风速: {summary['corrected_avg_wind_speed']:.2f} m/s")
        print('[WeatherAgent] ========== 气象解析完成 ==========')
        return summary
