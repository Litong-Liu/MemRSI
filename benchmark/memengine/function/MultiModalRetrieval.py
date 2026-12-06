from abc import ABC, abstractmethod
import os
import time


def _maybe_bypass_gme_version_guard():
    """
    gme-Qwen2-VL pins itself to transformers<4.52 via a SOFT require_version
    guard. On the pinned env (transformers 4.57, needed by vllm 0.18 / trl 1.4)
    that guard fires, GMEEncoder import raises, and retrieval SILENTLY falls back
    to CLIP — degrading EVERY retrieval path (SFT-data generation, GRPO env, and
    eval) with no error. Patch the soft guard before the gme remote code imports
    so GMEEncoder actually loads. Disable with MEMENGINE_GME_BYPASS_VERSION_GUARD=0
    if you'd rather stay on a transformers<4.52 sidecar env.
    """
    if os.environ.get("MEMENGINE_GME_BYPASS_VERSION_GUARD", "1") not in ("1", "true", "True"):
        return
    import transformers.utils.versions as _ver
    _orig = _ver.require_version

    def _patched(requirement, hint=None):
        if "transformers" in str(requirement) and "4.52" in str(requirement):
            return
        return _orig(requirement, hint)

    _ver.require_version = _patched
    import transformers.utils as _tu
    if hasattr(_tu, "require_version"):
        _tu.require_version = _patched


_maybe_bypass_gme_version_guard()

from memengine.function.Encoder import *
from memengine.function.MultiModalEncoder import CLIPEncoder, GMEEncoder, GMEHTTPEncoder, Qwen3VLEmbeddingEncoder#, MMEmbedEncoder
import numpy as np
import torch
import copy
import warnings

class MultiModalRetrieval:
    """
    Multimodal retrieval: Supports text, image, and mixed queries.
    """
    
    def __init__(self, config):
        self.config = config
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
        encoder_method = getattr(config.encoder, 'method', 'CLIPEncoder')
        if encoder_method == 'CLIPEncoder':
            self.encoder = CLIPEncoder(self.config.encoder)
        elif encoder_method == 'GMEEncoder':
            try:
                self.encoder = GMEEncoder(self.config.encoder)
            except ImportError as exc:
                if 'transformers<4.52.0' not in str(exc):
                    raise
                import sys
                print(
                    '[MultiModalRetrieval] *** GME UNAVAILABLE -> FALLING BACK TO CLIP. ***\n'
                    '  Retrieval quality (and train/eval parity) is degraded. The '
                    'transformers<4.52 version guard fired despite the bypass; set '
                    'MEMENGINE_GME_BYPASS_VERSION_GUARD=1 and check that gme can import.',
                    file=sys.stderr, flush=True,
                )
                warnings.warn('GMEEncoder unavailable; falling back to CLIPEncoder.')
                clip_config = copy.deepcopy(self.config.encoder)
                clip_config.method = 'CLIPEncoder'
                clip_config.name = 'clip-vit-base-patch32'
                clip_config.dimension = 512
                clip_config.path = 'openai/clip-vit-base-patch32'
                self.encoder = CLIPEncoder(clip_config)
        elif encoder_method == 'GMEHTTPEncoder':
            # Trainer validates the exact live 4.51.3 receipt before construction.
            self.encoder = GMEHTTPEncoder(self.config.encoder)
        elif encoder_method == 'Qwen3VLEmbeddingEncoder':
            # New stack (transformers>=4.57). Deliberately NO fallback: a wrong
            # environment must fail loudly, never degrade to CLIP.
            self.encoder = Qwen3VLEmbeddingEncoder(self.config.encoder)
        elif encoder_method == 'MMEmbedEncoder':
            self.encoder = MMEmbedEncoder(self.config.encoder)
        else:
            raise ValueError(f"Unsupported encoder method: {encoder_method}")
        
        # The tensorstore stores the embedding vectors of all memory.
        self.tensorstore = None
        
        # Storing metadata for each memory
        self.memory_metadata = []

        # Stage-0 observability only. Consumers may inspect this after a call;
        # it is never read by ranking and therefore cannot change retrieval.
        self.last_retrieval = {}
    
    def reset(self):
        self.tensorstore = None
        self.memory_metadata = []
        self.last_retrieval = {}
    
    def __normalize__(self, embedding):
        return torch.nn.functional.normalize(embedding, dim=-1)
    
    def add(self, obj):
        """
        Add an observation embedding to the retriever
        
        Args:
            obj: str or dict {'text': ..., 'image': ...}
        """
        embedding = self.encoder(obj, return_type='tensor')
        
        if self.config.mode == 'cosine':
            embedding = self.__normalize__(embedding)
        
        if self.tensorstore is None:
            self.tensorstore = embedding
        else:
            self.tensorstore = torch.cat([self.tensorstore, embedding], dim=0)
        
        metadata = {
            'has_text': isinstance(obj, str) or (isinstance(obj, dict) and 'text' in obj and obj['text']),
            'has_image': isinstance(obj, dict) and 'image' in obj and obj['image']
        }
        self.memory_metadata.append(metadata)
        
        return embedding
    
    def __calculate_scores__(self, query):
        """
        Calculate the similarity score between the query and all stored memories.
        """
        query_embedding = self.encoder(query, return_type='tensor')
        
        if self.config.mode == 'cosine':
            query_embedding = self.__normalize__(query_embedding)
        
        if self.config.mode in ['cosine', 'dot']:
            scores = torch.matmul(self.tensorstore, query_embedding.squeeze())
        elif self.config.mode == 'L2':
            scores = - torch.norm(
                self.tensorstore - query_embedding.squeeze(), 
                p=2, 
                dim=1
            )
        else:
            raise ValueError(f"Unrecognized mode: {self.config.mode}")
        
        return scores
    
    def __call__(self, query, topk='config', with_score=False, sort=True):
        """
        Search for the most similar memories to the query.
        """
        started = time.perf_counter()
        if self.tensorstore is None or self.tensorstore.size(0) == 0:
            self.last_retrieval = {
                'requested_topk': topk,
                'sort': bool(sort),
                'bank_size': 0,
                'scores': [],
                'indices': [],
                'latency_seconds': time.perf_counter() - started,
            }
            return torch.tensor([]) if not with_score else (torch.tensor([]), torch.tensor([]))
        
        scores = self.__calculate_scores__(query)
        
        if sort:
            scores, indices = torch.sort(scores, descending=True)
        else:
            indices = torch.arange(self.tensorstore.size(0))
        
        if topk is False:
            pass
        elif topk == 'config':
            k = min(self.config.topk, self.tensorstore.size(0))
            scores = scores[:k]
            indices = indices[:k]
        elif isinstance(topk, int):
            k = min(topk, self.tensorstore.size(0))
            scores = scores[:k]
            indices = indices[:k]

        self.last_retrieval = {
            'requested_topk': topk,
            'sort': bool(sort),
            'bank_size': int(self.tensorstore.size(0)),
            'scores': scores.detach().cpu().tolist(),
            'indices': indices.detach().cpu().tolist(),
            'latency_seconds': time.perf_counter() - started,
        }
        
        if with_score:
            return scores, indices
        else:
            return indices
    
    def update(self, index, obj):
        """Update the embedding at a certain location"""
        embedding = self.encoder(obj, return_type='tensor')
        
        if self.config.mode == 'cosine':
            embedding = self.__normalize__(embedding)
        
        self.tensorstore[index] = embedding.squeeze()
        
        if index < len(self.memory_metadata):
            self.memory_metadata[index] = {
                'has_text': isinstance(obj, str) or (isinstance(obj, dict) and 'text' in obj and obj['text']),
                'has_image': isinstance(obj, dict) and 'image' in obj and obj['image']
            }
    
    def delete(self, index):
        """Delete the embedding at a specific location"""
        self.tensorstore = torch.cat([
            self.tensorstore[:index], 
            self.tensorstore[index+1:]
        ])
        
        if index < len(self.memory_metadata):
            self.memory_metadata.pop(index)
    
    def get_tensor_by_ids(self, id_list):
        return self.tensorstore[id_list]
