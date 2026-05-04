"""
闭环反馈 Agent：对比预测与实际值，在线修正模型参数
"""
from typing import Dict, Any
import pandas as pd
import numpy as np
from utils.llm_client import LLMClient


class FeedbackAgent:
    """闭环反馈 Agent"""

    def __init__(self, config: Dict[str, Any], llm_client: LLMClient):
        self.config = config
        self.llm = llm_client
        self.enabled = config.get('enabled', True)
        self.max_history = config.get('max_history_hours', 72)
        self.retrain_threshold = config.get('retrain_threshold_rmse', 0.15)

    def run(self, forecast_result: Dict[str, Any],
            dispatch_result: Dict[str, Any],
            actual_df: pd.DataFrame = None) -> Dict[str, Any]:
        """
        执行闭环反馈：
        1. 计算预测偏差（RMSE、MAE、Bias）
        2. 诊断偏差来源
        3. 生成模型修正建议
        """
        print('\n[FeedbackAgent] ========== 启动闭环反馈 Agent ==========')

        result = {
            'metrics': {},
            'diagnosis': {},
            'recommendations': [],
            'llm_reasoning': '',
        }

        df = forecast_result['forecast_series']
        predicted = df['total_power_ensemble'].values

        # 如果没有真实数据，模拟生成带偏差的实际值
        if actual_df is None or 'actual_total_power' not in actual_df.columns:
            # 模拟实际值：在预测基础上叠加气象偏差
            np.random.seed(42)
            actual = predicted * (1 + np.random.normal(0, 0.08, len(predicted)))
            actual = np.clip(actual, 0, None)
        else:
            actual = actual_df['actual_total_power'].values

        # 计算误差指标
        mae = float(np.mean(np.abs(predicted - actual)))
        rmse = float(np.sqrt(np.mean((predicted - actual) ** 2)))
        mape = float(np.mean(np.abs((predicted - actual) / (actual + 1e-6))) * 100)
        bias = float(np.mean(predicted - actual))

        result['metrics'] = {
            'mae_mw': mae,
            'rmse_mw': rmse,
            'mape_percent': mape,
            'bias_mw': bias,
            'sample_count': len(predicted),
        }

        # 偏差来源简单诊断
        if abs(bias) > 5:
            source = 'NWP系统性偏差（风速/辐照度整体偏高或偏低）'
        elif mape > 12:
            source = '极端天气事件（云层突变、阵风等）'
        else:
            source = '随机波动（在可接受范围内）'

        result['diagnosis'] = {
            'primary_bias_source': source,
            'needs_retrain': rmse > (predicted.mean() * self.retrain_threshold),
            'predicted_mean_mw': float(predicted.mean()),
            'actual_mean_mw': float(actual.mean()),
        }

        # 修正建议
        recommendations = []
        if result['diagnosis']['needs_retrain']:
            recommendations.append('触发在线重训练：使用近72小时数据微调LSTM时序权重')
        if abs(bias) > 5:
            recommendations.append('NWP偏差校正：调整测风塔/辐照仪局地修正系数')
        if mape > 12:
            recommendations.append('引入短临外推：增加卫星云图与雷达数据融合模块')
        recommendations.append('每日生成预测质量报告并推送值班调度员')
        result['recommendations'] = recommendations

        # LLM 反馈诊断
        reasoning_prompt = (
            f"请作为新能源预测质检专家，分析以下预测偏差：\n"
            f"- RMSE: {rmse:.2f} MW\n"
            f"- MAPE: {mape:.1f}%\n"
            f"- Bias: {bias:.2f} MW\n"
            f"- 重训练阈值: {self.retrain_threshold}\n"
            f"- 偏差来源: {source}\n"
            f"请输出闭环反馈诊断与模型修正建议。"
        )
        llm_reasoning = self.llm.chat(
            system_prompt='你是一位新能源功率预测质检专家，擅长误差归因与模型迭代优化。请用中文输出分析过程。',
            user_prompt=reasoning_prompt
        )
        result['llm_reasoning'] = llm_reasoning

        print(f"[FeedbackAgent] RMSE: {rmse:.2f} MW | MAPE: {mape:.1f}% | Bias: {bias:.2f} MW")
        print(f"[FeedbackAgent] 主要偏差来源: {source}")
        print(f"[FeedbackAgent] 需要重训练: {result['diagnosis']['needs_retrain']}")
        print('[FeedbackAgent] ========== 闭环反馈完成 ==========')
        return result
