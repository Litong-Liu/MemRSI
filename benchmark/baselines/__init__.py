"""Evaluation library shared by the MemRSI evaluation scripts.

``datasets`` declares and audits the benchmark test splits, ``schema`` /
``images`` / ``vllm_qwen_backend`` implement the frozen Qwen3.5-9B answer
backend, and ``evaluation`` / ``judge_bedrock`` compute lexical metrics and
the Llama-3.3-70B judge score.  Import the submodules directly.
"""
