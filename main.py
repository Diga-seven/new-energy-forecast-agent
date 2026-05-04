"""
主程序入口：多Agent协作调度器
运行方式：
    python main.py
或指定配置：
    python main.py --config custom_config.yaml
"""
import argparse
import yaml
import sys
from pathlib import Path

# 修复 Windows PowerShell 中文显示问题
if sys.platform == 'win32':
    import io
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')
    sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding='utf-8')

# 添加项目根目录到路径
sys.path.insert(0, str(Path(__file__).parent))

from utils.llm_client import LLMClient
from utils.data_loader import load_or_generate_data
from agents.weather_agent import WeatherAgent
from agents.forecast_agent import ForecastAgent
from agents.dispatch_agent import DispatchAgent
from agents.feedback_agent import FeedbackAgent


def load_config(path: str = 'config.yaml') -> dict:
    with open(path, 'r', encoding='utf-8') as f:
        return yaml.safe_load(f)


def run_pipeline(config: dict):
    """执行多Agent协作长链推理管道"""
    print('=' * 60)
    print(f"项目: {config['project']['name']} | {config['project']['description']}")
    print(f"场站: {config['station']['name']} ({config['station']['wind_capacity_mw']}MW风 + {config['station']['solar_capacity_mw']}MW光)")
    print('=' * 60)

    # 初始化 LLM 客户端
    llm_client = LLMClient(config['llm'])

    # 1. 数据加载
    print('\n[Pipeline] >>> 阶段 1/5: 数据加载与预处理')
    df = load_or_generate_data(config)

    # 2. 气象解析 Agent
    print('\n[Pipeline] >>> 阶段 2/5: 气象解析 Agent (WeatherAgent)')
    weather_agent = WeatherAgent(config['agents']['weather'], llm_client)
    weather_result = weather_agent.run(df)

    # 3. 功率预测 Agent（核心长链推理）
    print('\n[Pipeline] >>> 阶段 3/5: 功率预测 Agent (ForecastAgent) - 长链推理')
    forecast_agent = ForecastAgent(config['agents']['forecast'], llm_client)
    forecast_result = forecast_agent.run(
        df=df,
        weather_result=weather_result,
        station_config=config['station'],
        model_config=config['models']
    )

    # 4. 调度优化 Agent（长链推理）
    print('\n[Pipeline] >>> 阶段 4/5: 调度优化 Agent (DispatchAgent) - 长链推理')
    dispatch_agent = DispatchAgent(config['agents']['dispatch'], llm_client)
    dispatch_result = dispatch_agent.run(
        forecast_result=forecast_result,
        dispatch_config=config['dispatch']
    )

    # 5. 闭环反馈 Agent
    print('\n[Pipeline] >>> 阶段 5/5: 闭环反馈 Agent (FeedbackAgent)')
    feedback_agent = FeedbackAgent(config['agents']['feedback'], llm_client)
    feedback_result = feedback_agent.run(
        forecast_result=forecast_result,
        dispatch_result=dispatch_result
    )

    # 汇总输出
    print('\n' + '=' * 60)
    print('[Pipeline] >>> 多Agent协作执行完毕，汇总报告')
    print('=' * 60)
    print(f"1. 气象修正后平均风速: {weather_result['corrected_avg_wind_speed']:.2f} m/s")
    print(f"2. 集成预测平均出力: {forecast_result['chain_steps'][1]['avg_total_power']:.1f} MW")
    print(f"3. 预测区间(95%): [{forecast_result['prediction_interval']['lower_mw']:.1f}, {forecast_result['prediction_interval']['upper_mw']:.1f}] MW")
    print(f"4. 调度计划平均出力: {dispatch_result['dispatch_plan']['planned_avg_power_mw']:.1f} MW")
    print(f"5. 旋转备用裕度: {dispatch_result['safety_check']['reserve_available_mw']:.1f} MW (需求: {dispatch_result['safety_check']['reserve_required_mw']:.1f} MW)")
    print(f"6. 预期净收益: {dispatch_result['economics']['net_revenue_yuan']:,.0f} 元")
    print(f"7. 预测误差 MAPE: {feedback_result['metrics']['mape_percent']:.1f}%")
    print(f"8. 模型修正建议: {len(feedback_result['recommendations'])} 条")
    print('=' * 60)
    print('\n提示: 本项目已切换至 Mock 模式运行（无需 LLM API Key）。')
    print('如需真实 LLM 推理，请在 config.yaml 中配置 api_key 或设置 OPENAI_API_KEY 环境变量。')
    print('=' * 60)

    return {
        'weather': weather_result,
        'forecast': forecast_result,
        'dispatch': dispatch_result,
        'feedback': feedback_result,
    }


def main():
    parser = argparse.ArgumentParser(description='新能源场站功率预测与调度优化 Agent')
    parser.add_argument('--config', default='config.yaml', help='配置文件路径')
    parser.add_argument('--output', default=None, help='结果输出JSON路径（可选）')
    args = parser.parse_args()

    config = load_config(args.config)
    results = run_pipeline(config)

    if args.output:
        import json
        # 移除 DataFrame 后保存
        serializable = {
            'weather': {k: v for k, v in results['weather'].items() if k != 'llm_reasoning'},
            'forecast': {k: v for k, v in results['forecast'].items() if k not in ('forecast_series', 'llm_chain_of_thought')},
            'dispatch': {k: v for k, v in results['dispatch'].items() if k != 'llm_reasoning'},
            'feedback': {k: v for k, v in results['feedback'].items() if k != 'llm_reasoning'},
        }
        with open(args.output, 'w', encoding='utf-8') as f:
            json.dump(serializable, f, ensure_ascii=False, indent=2)
        print(f'\n结果已保存至: {args.output}')


if __name__ == '__main__':
    main()
