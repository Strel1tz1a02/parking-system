# pricing.py
from datetime import datetime

def _to_dt(x):
    # MySQL 读出来通常是 datetime；也兼容传入字符串
    if isinstance(x, datetime):
        return x
    if isinstance(x, str):
        return datetime.strptime(x, "%Y-%m-%d %H:%M:%S")
    raise TypeError(f"Unsupported time type: {type(x)}")

def calc_fee(entry_time, exit_time) -> float:
    """
    entry_time/exit_time: 可以是 datetime 或 'YYYY-MM-DD HH:MM:SS'
    计费规则:2元/小时,不足1小时按1小时,封顶50
    
    """
    t1 = _to_dt(entry_time)
    t2 = _to_dt(exit_time)
    seconds = max(0, (t2 - t1).total_seconds())
    hours = int((seconds + 3600 - 1) // 3600)  # 向上取整
    fee = hours * 2.0
    return min(fee, 50.0)
