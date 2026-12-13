"""Pinned versions shared by the Modal image and the deploy workflow's test step. No imports.

bot/fast.py reproduces the Kronos reference sampler by reaching into the model's internals, and its float32
normalisation matches the reference only for the array layout these library versions produce. The deploy
workflow runs bot/test_fast.py against exactly these pins before every deploy.
"""
KRONOS_REPO = "https://github.com/shiyu-coder/Kronos"
KRONOS_COMMIT = "67b630e67f6a18c9e9be918d9b4337c960db1e9a"
TORCH = "torch==2.6.0"
TORCH_INDEX = "https://download.pytorch.org/whl/cpu"
NUMERICS = ["numpy==2.5.5", "pandas==3.1.2", "einops==0.8.2", "safetensors==0.8.0", "huggingface-hub==2.7.0", "tqdm==4.70.1"]
WORKER_EXTRAS = ["ccxt>=4.4,<5", "yfinance>=0.2.50,<2", "matplotlib>=3.8,<4", "requests>=2.31,<3"]
WEB = ["pandas==3.1.2", "numpy==2.5.5", "requests>=2.31,<3", "fastapi[standard]>=0.115,<1"]
