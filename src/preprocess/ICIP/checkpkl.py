#!/usr/bin/env python3
# view_first_row.py

import pickle
import sys
from pathlib import Path

pkl_path = Path('datasets/ICIP/dataset.pkl')

if not pkl_path.exists():
    sys.exit(f'[Error] 找不到文件：{pkl_path.resolve()}')

with pkl_path.open('rb') as f:
    data = pickle.load(f)

# 统一把“第一行”抽象为 data[0]
if isinstance(data, (list, tuple)):
    first = data[0]
elif hasattr(data, 'iloc'):          # pandas DataFrame
    first = data.iloc[0]
elif isinstance(data, dict):         # 假设按 key 排序后取第一条
    first = data[next(iter(data))]
else:
    sys.exit('[Error] 未知数据结构，无法提取“第一行”')

print('----- 第一行全部内容 -----')
print(first)