"""
数据加载与预处理模块：生成/加载模拟气象与功率数据
"""
import json
import random
import numpy as np
import pandas as pd
from datetime import datetime, timedelta
from pathlib import Path
from typing import Dict, Any, List


def generate_sample_data(config: Dict[str, Any], save_path: str) -> pd.DataFrame:
    """生成模拟的 24h 场站运行数据（15min 分辨率）"""
    steps = config["data"]["forecast_horizon_steps"]
    step_min = config["data"]["time_step_minutes"]
    start_time = datetime.now().replace(minute=0, second=0, microsecond=0)
    
    times = [start_time + timedelta(minutes=i * step_min) for i in range(steps)]
    hours = np.array([t.hour + t.minute / 60.0 for t in times])

    # 模拟气象：风速（考虑日变化 + 随机扰动）
    wind_speed_base = 6.0 + 4.0 * np.sin((hours - 6) * np.pi / 12)
    wind_speed = np.clip(wind_speed_base + np.random.normal(0, 1.2, steps), 0, 20)

    # 风向（主风向 NW，缓慢变化）
    wind_direction = 315 + np.random.normal(0, 15, steps)

    # 太阳辐照度（正午峰值，考虑云层扰动）
    irradiance = np.zeros(steps)
    for i, h in enumerate(hours):
        if 6 <= h <= 18:
            base = 1000 * np.sin((h - 6) * np.pi / 12)
            cloud_factor = 1.0 - random.uniform(0, 0.3) if random.random() > 0.8 else 1.0
            irradiance[i] = max(0, base * cloud_factor)

    # 环境温度
    temperature = 15 + 10 * np.sin((hours - 8) * np.pi / 12) + np.random.normal(0, 1.5, steps)

    # 气压
    pressure = 1013 + np.random.normal(0, 5, steps)

    # 湿度
    humidity = 50 + 20 * np.sin((hours - 14) * np.pi / 12) + np.random.normal(0, 5, steps)

    df = pd.DataFrame({
        "timestamp": [t.isoformat() for t in times],
        "hour": hours,
        "wind_speed_10m": np.round(wind_speed, 2),
        "wind_direction_10m": np.round(wind_direction, 1),
        "solar_irradiance": np.round(irradiance, 1),
        "temperature": np.round(temperature, 1),
        "pressure": np.round(pressure, 1),
        "humidity": np.round(humidity, 1),
    })

    # 保存为 JSON
    Path(save_path).parent.mkdir(parents=True, exist_ok=True)
    df.to_json(save_path, orient="records", force_ascii=False, indent=2)
    print(f"[DataLoader] 已生成模拟数据: {save_path} ({len(df)} 条记录)")
    return df


def load_or_generate_data(config: Dict[str, Any]) -> pd.DataFrame:
    path = config["data"]["sample_data_path"]
    if Path(path).exists():
        with open(path, "r", encoding="utf-8") as f:
            records = json.load(f)
        df = pd.DataFrame(records)
        print(f"[DataLoader] 已加载现有数据: {path} ({len(df)} 条记录)")
        return df
    return generate_sample_data(config, path)


def get_nwp_summary(df: pd.DataFrame) -> Dict[str, Any]:
    """提取数值天气预报（NWP）摘要，供 Agent 使用"""
    return {
        "avg_wind_speed": float(df["wind_speed_10m"].mean()),
        "max_wind_speed": float(df["wind_speed_10m"].max()),
        "avg_irradiance": float(df["solar_irradiance"].mean()),
        "max_irradiance": float(df["solar_irradiance"].max()),
        "avg_temperature": float(df["temperature"].mean()),
        "peak_solar_hour": int(df.loc[df["solar_irradiance"].idxmax(), "hour"]),
        "data_points": len(df),
    }
