"""
预测模型层：物理模型 + 数据驱动模型（模拟真实新能源功率预测算法）
"""
import numpy as np
import pandas as pd
from typing import Dict, Any, Tuple


class PhysicalModel:
    """基于设备物理特性的功率曲线模型"""

    def __init__(self, config: Dict[str, Any]):
        self.air_density = config['air_density']
        self.cut_in = config['cut_in_wind_speed']
        self.rated = config['rated_wind_speed']
        self.cut_out = config['cut_out_wind_speed']
        self.turbine_eff = config['turbine_efficiency']
        self.panel_eff = config['panel_efficiency']
        self.temp_coeff = config['temperature_coeff']

    def wind_power(self, wind_speed: np.ndarray, capacity_mw: float) -> np.ndarray:
        """
        简化风力发电功率曲线：
        - cut_in 以下：0
        - cut_in ~ rated：按风速立方近似
        - rated ~ cut_out：满发
        - cut_out 以上：0（切出保护）
        """
        power = np.zeros_like(wind_speed)
        mask_rated = (wind_speed >= self.rated) & (wind_speed < self.cut_out)
        mask_partial = (wind_speed >= self.cut_in) & (wind_speed < self.rated)

        power[mask_rated] = capacity_mw
        partial = capacity_mw * ((wind_speed[mask_partial] ** 3 - self.cut_in ** 3) /
                                  (self.rated ** 3 - self.cut_in ** 3))
        power[mask_partial] = np.clip(partial, 0, capacity_mw)
        return np.round(power, 2)

    def solar_power(self, irradiance: np.ndarray, temperature: np.ndarray,
                    capacity_mw: float) -> np.ndarray:
        """简化光伏出力模型（考虑温度衰减）"""
        t_ref = 25.0
        power = capacity_mw * (irradiance / 1000.0) * (
            1 + self.temp_coeff * (temperature - t_ref)
        )
        power = np.clip(power, 0, capacity_mw)
        return np.round(power, 2)

    def predict(self, df: pd.DataFrame, station_config: Dict[str, Any]) -> pd.DataFrame:
        wind_cap = station_config['wind_capacity_mw']
        solar_cap = station_config['solar_capacity_mw']
        df = df.copy()
        df['wind_power_physical'] = self.wind_power(df['wind_speed_10m'].values, wind_cap)
        df['solar_power_physical'] = self.solar_power(
            df['solar_irradiance'].values, df['temperature'].values, solar_cap
        )
        df['total_power_physical'] = df['wind_power_physical'] + df['solar_power_physical']
        return df


class DataDrivenModel:
    """
    模拟数据驱动模型（XGBoost + LSTM 集成）
    在真实场景中这里会加载训练好的 .pkl / .onnx 模型
    """

    def __init__(self, config: Dict[str, Any]):
        self.weights = config['ensemble_weights']

    def predict(self, df: pd.DataFrame, physical_df: pd.DataFrame) -> pd.DataFrame:
        """
        模拟集成预测：
        - XGBoost：修正 NWP 系统性偏差（模拟残差修正）
        - LSTM：捕捉时序趋势（模拟趋势项）
        - Physical：物理约束基线
        """
        df = df.copy()
        n = len(df)

        # 模拟 XGBoost 修正（基于风速的残差）
        xgboost_wind_correction = 1.0 + 0.05 * np.sin(np.linspace(0, 4 * np.pi, n))
        xgboost_solar_correction = 1.0 - 0.03 * np.cos(np.linspace(0, 2 * np.pi, n))

        # 模拟 LSTM 趋势修正
        lstm_wind_trend = 1.0 - 0.02 * np.linspace(0, 1, n)
        lstm_solar_trend = 1.0 + 0.04 * (np.random.rand(n) - 0.5)

        wind_phys = physical_df['wind_power_physical'].values
        solar_phys = physical_df['solar_power_physical'].values

        w = self.weights
        df['wind_power_xgboost'] = np.clip(wind_phys * xgboost_wind_correction, 0, 120)
        df['wind_power_lstm'] = np.clip(wind_phys * lstm_wind_trend, 0, 120)
        df['wind_power_ensemble'] = (
            w['xgboost'] * df['wind_power_xgboost'] +
            w['lstm'] * df['wind_power_lstm'] +
            w['physical'] * wind_phys
        )

        df['solar_power_xgboost'] = np.clip(solar_phys * xgboost_solar_correction, 0, 80)
        df['solar_power_lstm'] = np.clip(solar_phys * lstm_solar_trend, 0, 80)
        df['solar_power_ensemble'] = (
            w['xgboost'] * df['solar_power_xgboost'] +
            w['lstm'] * df['solar_power_lstm'] +
            w['physical'] * solar_phys
        )

        df['total_power_ensemble'] = df['wind_power_ensemble'] + df['solar_power_ensemble']
        return df

    def prediction_interval(self, df: pd.DataFrame, confidence: float = 0.95) -> Tuple[np.ndarray, np.ndarray]:
        """模拟预测区间：基于集成方差估计"""
        # 简单模拟：以 ensemble 为中心，±10% 作为基础区间，再叠加随机扰动
        center = df['total_power_ensemble'].values
        width = center * 0.10 + np.random.normal(5, 2, len(center))
        lower = np.clip(center - width, 0, None)
        upper = center + width
        return lower, upper
