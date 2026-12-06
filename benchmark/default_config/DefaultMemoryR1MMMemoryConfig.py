"""
Default config for MemoryR1MMMemory.

By default, the manager is disabled. This means MemoryR1MMMemory behaves like
baseline MMMemory until you configure a trained manager endpoint.

To enable an OpenAI-compatible manager endpoint, set:

    DEFAULT_MEMORYR1_MMMEMORY["manager"]["enabled"] = True
    DEFAULT_MEMORYR1_MMMEMORY["manager"]["mode"] = "api"
    DEFAULT_MEMORYR1_MMMEMORY["manager"]["model"] = "your-manager-model"
    DEFAULT_MEMORYR1_MMMEMORY["manager"]["base_url"] = "http://localhost:8000/v1"
    DEFAULT_MEMORYR1_MMMEMORY["manager"]["api_key"] = "EMPTY"

or use environment variables:

    MEMORY_R1_MANAGER_MODEL
    MEMORY_R1_MANAGER_BASE_URL
    MEMORY_R1_MANAGER_API_KEY
    MEMORY_R1_MANAGER_LOG
"""

import copy
import os

try:
    from default_config.DefaultMMMemoryConfig import DEFAULT_MMMEMORY
except Exception:
    from .DefaultMMMemoryConfig import DEFAULT_MMMEMORY


DEFAULT_MEMORYR1_MMMEMORY = copy.deepcopy(DEFAULT_MMMEMORY)

DEFAULT_MEMORYR1_MMMEMORY["name"] = "MemoryR1MMMemory"

# Ensure MMMemoryRecall truncation has a valid tokenizer path.
# The upstream DEFAULT_MMMEMORY may inherit DEFAULT_BACKBONE_PATH="",
# which makes AutoTokenizer.from_pretrained("") fail.
_TRUNCATION_TOKENIZER = os.environ.get(
    "MEMORY_R1_TRUNCATION_TOKENIZER",
    "Qwen/Qwen2.5-7B-Instruct",
)

if (
    "recall" in DEFAULT_MEMORYR1_MMMEMORY
    and "truncation" in DEFAULT_MEMORYR1_MMMEMORY["recall"]
):
    DEFAULT_MEMORYR1_MMMEMORY["recall"]["truncation"]["path"] = _TRUNCATION_TOKENIZER

if "truncation" in DEFAULT_MEMORYR1_MMMEMORY:
    DEFAULT_MEMORYR1_MMMEMORY["truncation"]["path"] = _TRUNCATION_TOKENIZER

DEFAULT_MEMORYR1_MMMEMORY["manager"] = {
    # Default disabled for safe compatibility.
    # When disabled, behavior is exactly baseline ADD.
    "enabled": True,

    # Supported:
    #   disabled
    #   add
    #   heuristic
    #   api
    "mode": os.environ.get("MEMORY_R1_MANAGER_MODE", "add"),

    # Decision granularity:
    #   "episode" = manager decides on EACH incoming observation (per-turn).
    #   "session" = manager sees the WHOLE session and emits one batch of actions
    #               (the bank is flushed per session; must match the granularity
    #               the manager was trained for).
    "granularity": os.environ.get("MEMORY_R1_MANAGER_GRANULARITY", "session"),

    # Number of old memories shown to the manager before writing.
    "related_topk": 10,

    # Entity-registry pinning: up to this many entity_overview records are
    # APPENDED to the related list (beyond related_topk) so recurring entities'
    # overviews are always visible and UPDATE-targetable, and so the
    # "Known entities" registry block in the prompt can list them. 0 disables.
    "overview_pin_cap": 12,

    # Prompt compactness.
    "max_prompt_text_chars": 700,

    # Safe fallback if manager output is invalid.
    "fallback_operation": "ADD",
    
    # Local in-process manager (mode="local").
    "base_model": os.environ.get("MEMORY_R1_MANAGER_BASE_MODEL", "Qwen/Qwen2.5-7B-Instruct"),
    "adapter_path": os.environ.get("MEMORY_R1_MANAGER_ADAPTER", ""),
    "dtype": os.environ.get("MEMORY_R1_MANAGER_DTYPE", "bf16"),
    # Must hold the ~5k-token system prompt PLUS a whole session segment +
    # related memories (a real 22-round session prompt measures ~9k tokens);
    # left-truncation would otherwise drop the instructions.
    "max_prompt_length": int(os.environ.get("MEMORY_R1_MANAGER_MAX_PROMPT_LENGTH", "12288")),

    # OpenAI-compatible manager endpoint.
    # Can also be passed via environment variables.
    "model": os.environ.get("MEMORY_R1_MANAGER_MODEL", ""),
    "base_url": os.environ.get("MEMORY_R1_MANAGER_BASE_URL", ""),
    "api_key": os.environ.get("MEMORY_R1_MANAGER_API_KEY", "EMPTY"),
    "temperature": float(os.environ.get("MEMORY_R1_MANAGER_TEMPERATURE", "0.0")),
    # A whole-session transaction is ~3-4k tokens.
    "max_tokens": int(os.environ.get("MEMORY_R1_MANAGER_MAX_TOKENS", "4096")),
    # Whole-session transactions can take minutes to generate; a short timeout
    # turns slow sessions into retry loops that re-pay the timeout every time.
    "timeout": int(os.environ.get("MEMORY_R1_MANAGER_TIMEOUT", "600")),

    # Optional JSONL log file (run_eval.sh sets MEMORY_R1_MANAGER_LOG instead).
    "log_path": os.environ.get("MEMORY_R1_MANAGER_LOG", "runs/manager_log.jsonl"),
}