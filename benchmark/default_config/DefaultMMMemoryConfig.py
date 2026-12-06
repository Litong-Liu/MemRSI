from default_config.DefaultOperationConfig import *
from default_config.DefaultUtilsConfig import *
from default_config.DefaultGlobalConfig import *
import os

# CLIP Encoder Configuration
DEFAULT_CLIP_ENCODER = {
    'method': 'CLIPEncoder',
    'name': 'clip-vit-base-patch32',
    'dimension': 512,
    'path': '' # [Replace with your default CLIP model path (if available)]
}

# GME Qwen2-VL-2B Encoder Configuration
DEFAULT_GME_ENCODER = {
    'method': 'GMEEncoder',
    'name': 'gme-qwen2-vl-2b',
    'dimension': 1536,  # GME-2B outputs 1536-dimensional embeddings
    'path': os.environ.get(
        'MEMENGINE_GME_PATH',
        'Alibaba-NLP/gme-Qwen2-VL-2B-Instruct',
    )
}


# Qwen3-VL-Embedding-2B (new stack; native transformers>=4.57, no remote code).
DEFAULT_QWEN3VL_ENCODER = {
    'method': 'Qwen3VLEmbeddingEncoder',
    'name': 'qwen3-vl-embedding-2b',
    'dimension': 2048,
    'path': os.environ.get(
        'MEMENGINE_QWEN3VL_EMB_PATH',
        'Qwen/Qwen3-VL-Embedding-2B',
    ),
    'instruction': "Represent the user's input.",
}

# Stack switch. MEMENGINE_ENCODER=gme (default; GME retriever, transformers 4.51.3
# overlay) or qwen3vl_emb (Qwen3-VL-Embedding write-time retriever, transformers>=4.57).
_ENCODER_CHOICE = os.environ.get('MEMENGINE_ENCODER', 'gme').strip().lower()
if _ENCODER_CHOICE in ('', 'gme'):
    DEFAULT_MM_ENCODER = DEFAULT_GME_ENCODER
elif _ENCODER_CHOICE in ('qwen3vl_emb', 'qwen3vl', 'qwen3-vl-embedding'):
    DEFAULT_MM_ENCODER = DEFAULT_QWEN3VL_ENCODER
else:
    raise ValueError(f"Unsupported MEMENGINE_ENCODER={_ENCODER_CHOICE!r} (use gme or qwen3vl_emb)")

# MultiModal Retrieval Configuration
DEFAULT_MULTIMODAL_RETRIEVAL = {
    'method': 'MultiModalRetrieval',
    'encoder': DEFAULT_MM_ENCODER,
    'mode': 'cosine',
    'topk': DEFAULT_RETRIEVAL_TOP_K, 
}

DEFAULT_MULTIMODAL_UTILIZATION = {
    'method': 'MultiModalUtilization',
    'prefix': '[Memory Start]',
    'suffix': '[Memory End]',
    'list_config': {
        'index': True,  
        'sep': '\n'     
    }
}

# MMMemory Store Configuration
DEFAULT_MMMEMORY_STORE = {
    'method': 'MMMemoryStore',
}

# MMMemory Recall Configuration
DEFAULT_MMMEMORY_RECALL = {
    'method': 'MMMemoryRecall',
    'truncation': DEFAULT_TRUNCATION,
    'utilization': DEFAULT_MULTIMODAL_UTILIZATION,  
    'multimodal_retrieval': DEFAULT_MULTIMODAL_RETRIEVAL,
    'empty_memory': 'None'
}

# Complete MMMemory Configuration
DEFAULT_MMMEMORY = {
    'name': 'MMMemory',
    'is_multimodal': True,
    'storage': DEFAULT_LINEAR_STORAGE,
    'recall': DEFAULT_MMMEMORY_RECALL,
    'store': DEFAULT_MMMEMORY_STORE,
    'multimodal_retrieval': DEFAULT_MULTIMODAL_RETRIEVAL,
    'display': DEFAULT_DISPLAY,
    'global_config': DEFAULT_GLOBAL_CONFIG
}
