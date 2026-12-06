from abc import ABC, abstractmethod
import torch
from transformers import CLIPProcessor, CLIPModel, AutoModel
from PIL import Image
import requests
from io import BytesIO
import os
import warnings
import json
import urllib.error
import urllib.request

def _first_tensor(value):
    """Return the first tensor nested inside common model-output containers."""
    if torch.is_tensor(value):
        return value

    if value is None:
        return None

    if isinstance(value, dict):
        preferred_keys = (
            'pooler_output',
            'text_embeds',
            'image_embeds',
            'embeds',
            'embedding',
            'embeddings',
            'last_hidden_state',
        )
        for key in preferred_keys:
            tensor = _first_tensor(value.get(key))
            if tensor is not None:
                return tensor
        for item in value.values():
            tensor = _first_tensor(item)
            if tensor is not None:
                return tensor
        return None

    if hasattr(value, 'to_tuple'):
        return _first_tensor(value.to_tuple())

    if isinstance(value, (list, tuple)):
        for item in value:
            tensor = _first_tensor(item)
            if tensor is not None:
                return tensor

    return None


def _model_output_to_tensor(output, output_name='embedding'):
    """
    Convert HF ModelOutput-style objects into a tensor before normalization.

    Some GME remote-code versions return BaseModelOutputWithPooling from
    get_*_embeddings; torch normalization expects a Tensor.
    """
    tensor = None

    preferred_attrs = (
        'pooler_output',
        'text_embeds',
        'image_embeds',
        'embeds',
        'embedding',
        'embeddings',
        'last_hidden_state',
    )
    for attr in preferred_attrs:
        if hasattr(output, attr):
            candidate = getattr(output, attr)
            tensor = _first_tensor(candidate)
            if tensor is not None:
                break

    if tensor is None:
        tensor = _first_tensor(output)

    if tensor is None:
        raise TypeError(
            f"{output_name} must be a torch.Tensor or contain one; "
            f"got {type(output).__name__}"
        )

    if tensor.dim() == 1:
        tensor = tensor.unsqueeze(0)
    elif tensor.dim() > 2:
        tensor = tensor.mean(dim=1)

    return tensor


def _normalize_embedding(output, output_name='embedding'):
    tensor = _model_output_to_tensor(output, output_name=output_name)
    return tensor / torch.norm(tensor, dim=-1, keepdim=True).clamp(min=1e-12)


class BaseMultiModalEncoder(ABC):
    """
    Encoder for multimodal data (text + image).
    """
    def __init__(self, config):
        self.config = config
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    def reset(self):
        pass
    
    @abstractmethod
    def encode_text(self, text, return_type='numpy'):
        pass
    
    @abstractmethod
    def encode_image(self, image_path_or_url, return_type='numpy'):
        pass
    
    @abstractmethod
    def encode_multimodal(self, text=None, image=None, return_type='numpy'):
        pass


class CLIPEncoder(BaseMultiModalEncoder):
    """
    CLIP-based multimodal encoder for text and images.
    """
    def __init__(self, config):
        super().__init__(config)
        
        model_name = getattr(config, 'path', 'openai/clip-vit-base-patch32')
        print(f"Loading CLIP model: {model_name}")
        self.model = CLIPModel.from_pretrained(model_name).to(self.device)
        self.processor = CLIPProcessor.from_pretrained(model_name)
        self.model.eval()  # Set to evaluation mode
        print(f"CLIP model loaded successfully on {self.device}")
    
    def _load_image(self, image_path_or_url):
        """Load image from local path or URL."""
        if os.path.isabs(image_path_or_url) or image_path_or_url.startswith('http://') or image_path_or_url.startswith('https://'):
            image_path_or_url = image_path_or_url
        else:
            # Only relative paths are prefixed.
            image_path_or_url = "" + image_path_or_url # [Replace with your default absolute path]
        print("image_path_or_url: ", image_path_or_url)
        try:
            if image_path_or_url.startswith('http://') or image_path_or_url.startswith('https://'):
                # Load from URL
                response = requests.get(image_path_or_url, timeout=10)
                image = Image.open(BytesIO(response.content)).convert('RGB')
            else:
                # Load from local path
                if not os.path.exists(image_path_or_url):
                    raise FileNotFoundError(f"Image file not found: {image_path_or_url}")
                image = Image.open(image_path_or_url).convert('RGB')
            return image
        except Exception as e:
            print(f"Error loading image {image_path_or_url}: {e}")
            return Image.new('RGB', (224, 224), color='white')
    
    def encode_text(self, text, return_type='numpy'):
        """Encode text into embeddings."""
        if not text or text.strip() == '':
            text = " "
        
        inputs = self.processor(text=[text], return_tensors="pt", padding=True, truncation=True)
        inputs = {k: v.to(self.device) for k, v in inputs.items()}
        
        with torch.no_grad():
            text_features = self.model.get_text_features(**inputs)
            text_features = text_features / text_features.norm(dim=-1, keepdim=True)
        
        if return_type == 'numpy':
            return text_features.cpu().numpy()
        elif return_type == 'tensor':
            return text_features
        else:
            raise ValueError(f"Unrecognized return type: {return_type}")
    
    def encode_image(self, image_path_or_url, return_type='numpy'):
        """Encode image into embeddings."""
        image = self._load_image(image_path_or_url)
        
        inputs = self.processor(images=image, return_tensors="pt")
        inputs = {k: v.to(self.device) for k, v in inputs.items()}
        
        with torch.no_grad():
            image_features = self.model.get_image_features(**inputs)
            image_features = image_features / image_features.norm(dim=-1, keepdim=True)
        
        if return_type == 'numpy':
            return image_features.cpu().numpy()
        elif return_type == 'tensor':
            return image_features
        else:
            raise ValueError(f"Unrecognized return type: {return_type}")
    
    def encode_multimodal(self, text=None, image=None, return_type='numpy'):
        """
        Encode multimodal data (text and/or image).
        If both are provided, average the embeddings.
        """
        embeddings = []
        
        if text is not None and text.strip() != '':
            text_emb = self.encode_text(text, return_type='tensor')
            embeddings.append(text_emb)
        
        if image is not None:
            image_emb = self.encode_image(image.get('path'), return_type='tensor')
            embeddings.append(image_emb)
        
        if not embeddings:
            # If both are empty, encode empty text
            return self.encode_text(" ", return_type=return_type)
        
        # Average the embeddings if both modalities are present
        if len(embeddings) > 1:
            combined = torch.mean(torch.stack(embeddings), dim=0)
        else:
            combined = embeddings[0]
        
        # Normalize
        combined = combined / combined.norm(dim=-1, keepdim=True)
        
        if return_type == 'numpy':
            return combined.cpu().numpy()
        elif return_type == 'tensor':
            return combined
        else:
            raise ValueError(f"Unrecognized return type: {return_type}")
    
    def __call__(self, obj, return_type='numpy'):
        """
        Main entry point. obj can be:
        - str: treated as text
        - dict with 'text' and/or 'image' keys
        """
        if isinstance(obj, str):
            return self.encode_text(obj, return_type)
        elif isinstance(obj, dict):
            text = obj.get('text', '')
            image = obj.get('image', None)
            return self.encode_multimodal(text, image, return_type)
        else:
            raise ValueError(f"Unsupported input type: {type(obj)}")


class GMEEncoder(BaseMultiModalEncoder):
    """
    GME (General Multimodal Embedding) Qwen2-VL-based encoder for text and images.
    Supports unified multimodal representations for Any2Any Search.
    """
    def __init__(self, config):
        super().__init__(config)
        
        model_name = getattr(config, 'path', 'Alibaba-NLP/gme-Qwen2-VL-7B-Instruct')
        if not model_name or model_name == 'Alibaba-NLP/gte-multimodal-base':
            # The old gte-multimodal-base repo id no longer resolves.
            model_name = 'Alibaba-NLP/gme-Qwen2-VL-2B-Instruct'
        print(f"Loading GME model: {model_name}")
        
        # Ask Transformers for the checkpoint-loading report. Merely creating a
        # GMEEncoder is not enough: on transformers>=4.52 the renamed Qwen2-VL
        # module layout can leave the language/vision backbones newly initialized
        # while still returning a working Python object.
        load_result = AutoModel.from_pretrained(
            model_name,
            torch_dtype=torch.float16 if self.device.type == 'cuda' else torch.float32,
            device_map='auto',
            trust_remote_code=True,
            output_loading_info=True,
        )
        if isinstance(load_result, tuple) and len(load_result) == 2:
            self.model, loading_info = load_result
        else:
            # Custom remote code should inherit PreTrainedModel.from_pretrained
            # and return (model, info) above. Treat absence of the report as an
            # integrity failure for strict Stage-0 runs.
            self.model = load_result
            loading_info = None

        named_parameters = {name for name, _ in self.model.named_parameters()}
        missing_keys = list((loading_info or {}).get('missing_keys', []))
        unexpected_keys = list((loading_info or {}).get('unexpected_keys', []))
        mismatched_keys = list((loading_info or {}).get('mismatched_keys', []))
        error_msgs = list((loading_info or {}).get('error_msgs', []))
        missing_parameters = [key for key in missing_keys if key in named_parameters]
        self.checkpoint_load_report = {
            'loading_info_available': loading_info is not None,
            'model_parameter_key_count': len(named_parameters),
            'missing_key_count': len(missing_keys),
            'missing_parameter_key_count': len(missing_parameters),
            'unexpected_key_count': len(unexpected_keys),
            'mismatched_key_count': len(mismatched_keys),
            'error_message_count': len(error_msgs),
            'missing_parameter_key_examples': missing_parameters[:20],
            'unexpected_key_examples': unexpected_keys[:20],
            'mismatched_key_examples': [str(item) for item in mismatched_keys[:20]],
            'error_message_examples': [str(item) for item in error_msgs[:20]],
        }
        self.checkpoint_load_report['integrity_ok'] = bool(
            self.checkpoint_load_report['loading_info_available']
            and not missing_parameters
            and not unexpected_keys
            and not mismatched_keys
            and not error_msgs
        )
        print(
            "GME checkpoint load report: "
            f"integrity_ok={self.checkpoint_load_report['integrity_ok']} "
            f"parameters={len(named_parameters)} "
            f"missing_parameters={len(missing_parameters)} "
            f"unexpected={len(unexpected_keys)} "
            f"mismatched={len(mismatched_keys)} "
            f"errors={len(error_msgs)}"
        )
        self.model.eval()  # Set to evaluation mode
        print(f"GME model loaded successfully on {self.device}")
    
    def _load_image(self, image_path_or_url):
        """Load image from local path or URL."""
        # If already absolute path or URL, use directly
        if os.path.isabs(image_path_or_url) or image_path_or_url.startswith('http://') or image_path_or_url.startswith('https://'):
            final_path = image_path_or_url
        else:
            # Only add prefix for relative paths
            final_path = "" + image_path_or_url # [Replace with your default absolute path]
        
        try:
            if final_path.startswith('http://') or final_path.startswith('https://'):
                # Load from URL
                response = requests.get(final_path, timeout=10)
                image = Image.open(BytesIO(response.content)).convert('RGB')
            else:
                # Load from local path
                if not os.path.exists(final_path):
                    raise FileNotFoundError(f"Image file not found: {final_path}")
                image = Image.open(final_path).convert('RGB')
            return image
        except Exception as e:
            print(f"Error loading image {image_path_or_url} (tried {final_path}): {e}")
            # Return a blank image as fallback
            return Image.new('RGB', (224, 224), color='white')
    
    def encode_text(self, text, return_type='numpy'):
        """Encode text into embeddings."""
        if not text or text.strip() == '':
            text = " "
        
        with torch.no_grad():
            text_emb = self.model.get_text_embeddings(texts=[text])
            text_emb = _normalize_embedding(text_emb, output_name='GME text embedding')
        
        if return_type == 'numpy':
            return text_emb.cpu().numpy()
        elif return_type == 'tensor':
            return text_emb
        else:
            raise ValueError(f"Unrecognized return type: {return_type}")
    
    def encode_image(self, image_path_or_url, return_type='numpy'):
        """Encode image into embeddings."""
        image = self._load_image(image_path_or_url)
        
        with torch.no_grad():
            # GME API: get_image_embeddings expects images as list of PIL Image
            image_emb = self.model.get_image_embeddings(images=[image])
            image_emb = _normalize_embedding(image_emb, output_name='GME image embedding')
        
        if return_type == 'numpy':
            return image_emb.cpu().numpy()
        elif return_type == 'tensor':
            return image_emb
        else:
            raise ValueError(f"Unrecognized return type: {return_type}")
    
    def encode_multimodal(self, text=None, image=None, return_type='numpy'):
        """
        Encode multimodal data (text and/or image).
        GME supports single-modal (text/image) and fused-modal embeddings.
        If both are provided, we use fused-modal embedding for better representation.
        """
        # Determine which encoding method to use
        has_text = text is not None and text.strip() != ''
        has_image = image is not None
        
        if has_text and has_image:
            # Fused-modal embedding: best for multimodal representation
            image_path = image.get('path')
            loaded_image = self._load_image(image_path)
            with torch.no_grad():
                fused_emb = self.model.get_fused_embeddings(texts=[text], images=[loaded_image])
                fused_emb = _normalize_embedding(fused_emb, output_name='GME fused embedding')
            
            if return_type == 'numpy':
                return fused_emb.cpu().numpy()
            elif return_type == 'tensor':
                return fused_emb
            else:
                raise ValueError(f"Unrecognized return type: {return_type}")
        
        elif has_text:
            # Single-modal text embedding
            return self.encode_text(text, return_type)
        
        elif has_image:
            # Single-modal image embedding
            return self.encode_image(image.get('path'), return_type)
        
        else:
            # If both are empty, encode empty text
            return self.encode_text(" ", return_type)
    
    def __call__(self, obj, return_type='numpy'):
        """
        Main entry point. obj can be:
        - str: treated as text
        - dict with 'text' and/or 'image' keys
        """
        if isinstance(obj, str):
            return self.encode_text(obj, return_type)
        elif isinstance(obj, dict):
            text = obj.get('text', '')
            image = obj.get('image', None)
            return self.encode_multimodal(text, image, return_type)
        else:
            raise ValueError(f"Unsupported input type: {type(obj)}")


class GMEHTTPEncoder(BaseMultiModalEncoder):
    """Fail-closed proxy to a receipt-bound Transformers-4.51.3 GME process.

    There is deliberately no local encoder fallback. The receipt is validated
    by the official trainer before this object is constructed; its boot ID and
    bearer token bind every response to that exact live process.
    """

    def __init__(self, config):
        super().__init__(config)
        self.base_url = str(getattr(config, 'base_url', '')).rstrip('/')
        self.auth_token = str(getattr(config, 'auth_token', ''))
        self.boot_id = str(getattr(config, 'boot_id', ''))
        self.transport_authorization_sha256 = str(
            getattr(config, 'transport_authorization_sha256', '')
            or os.environ.get('MEMENGINE_GME_REMOTE_TRANSPORT_AUTHORIZATION_SHA256', '')
            or ''
        )
        self.transport = str(
            getattr(config, 'transport', '')
            or (
                'authenticated-cluster-http-json-v1'
                if self.transport_authorization_sha256
                else 'localhost-http-json-v1'
            )
        )
        self.timeout = float(getattr(config, 'timeout', 120.0))
        self._opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        local_transport = (
            self.transport == 'localhost-http-json-v1'
            and self.base_url.startswith('http://127.0.0.1:')
            and not self.transport_authorization_sha256
        )
        remote_transport = (
            self.transport == 'authenticated-cluster-http-json-v1'
            and self.base_url.startswith('http://')
            and not self.base_url.startswith('http://127.0.0.1:')
            and len(self.transport_authorization_sha256) == 64
        )
        if not (local_transport or remote_transport):
            raise RuntimeError(
                'GMEHTTPEncoder requires either sealed localhost transport or '
                f'sealed authenticated cluster transport, got {self.base_url!r}'
            )
        if len(self.auth_token) != 64 or len(self.boot_id) < 32:
            raise RuntimeError('GMEHTTPEncoder requires a validated receipt binding')

    def _request(self, operation, return_type, **payload):
        if return_type not in ('numpy', 'tensor'):
            raise ValueError(f'Unrecognized return type: {return_type}')
        document = {
            'operation': operation,
            'return_type': return_type,
            **payload,
        }
        request = urllib.request.Request(
            f'{self.base_url}/embed',
            data=json.dumps(document, separators=(',', ':')).encode('utf-8'),
            headers={
                'Content-Type': 'application/json',
                'Authorization': f'Bearer {self.auth_token}',
            },
            method='POST',
        )
        try:
            with self._opener.open(request, timeout=self.timeout) as response:
                result = json.loads(response.read().decode('utf-8'))
        except urllib.error.HTTPError as error:
            # Read exactly once and never retry.  The bounded body contains the
            # server-side request id and sanitized diagnostics needed to
            # distinguish malformed input from CUDA/runtime failures.
            raw_body = error.read(16385)
            truncated = len(raw_body) > 16384
            raw_body = raw_body[:16384]
            body_text = raw_body.decode('utf-8', errors='replace')
            try:
                body = json.loads(body_text)
            except json.JSONDecodeError:
                body = {'unparsed_body': body_text}
            raise RuntimeError(
                'GME 4.51 sidecar request failed closed '
                f'at {self.base_url}: HTTP {error.code}; '
                f'body_truncated={truncated}; body={body!r}'
            ) from error
        except (OSError, urllib.error.URLError, json.JSONDecodeError) as error:
            raise RuntimeError(
                f'GME 4.51 sidecar request failed closed at {self.base_url}: {error}'
            ) from error
        if result.get('boot_id') != self.boot_id or result.get('shape') != [1, 1536]:
            raise RuntimeError(f'GME 4.51 sidecar response binding mismatch: {result!r}')
        dtype_name = result.get('dtype')
        dtypes = {
            'float16': torch.float16,
            'bfloat16': torch.bfloat16,
            'float32': torch.float32,
        }
        if dtype_name not in dtypes:
            raise RuntimeError(f'GME 4.51 sidecar returned unsupported dtype: {dtype_name!r}')
        embedding = torch.tensor(
            result.get('embedding'), dtype=dtypes[dtype_name], device=self.device
        )
        if embedding.shape != (1, 1536) or not torch.isfinite(embedding).all():
            raise RuntimeError(
                f'GME 4.51 sidecar returned invalid embedding shape/values: {embedding.shape}'
            )
        if return_type == 'tensor':
            return embedding
        return embedding.cpu().numpy()

    def encode_text(self, text, return_type='numpy'):
        return self._request('text', return_type, text=text)

    def encode_image(self, image_path_or_url, return_type='numpy'):
        return self._request('image', return_type, image=image_path_or_url)

    def encode_multimodal(self, text=None, image=None, return_type='numpy'):
        return self._request('multimodal', return_type, text=text, image=image)

    def __call__(self, obj, return_type='numpy'):
        if not isinstance(obj, (str, dict)):
            raise ValueError(f'Unsupported input type: {type(obj)}')
        return self._request('call', return_type, object=obj)


_QWEN3VL_EMBED_CLASS = None


def _qwen3vl_embedding_model_class():
    """Lazily build the Qwen3-VL embedding wrapper (transformers>=4.57 only)."""
    global _QWEN3VL_EMBED_CLASS
    if _QWEN3VL_EMBED_CLASS is None:
        from transformers.models.qwen3_vl.modeling_qwen3_vl import Qwen3VLModel, Qwen3VLPreTrainedModel

        class Qwen3VLForEmbedding(Qwen3VLPreTrainedModel):
            """Backbone-only Qwen3-VL (same construction as the official
            scripts/qwen3_vl_embedding.py): weights `model.*` load exactly, `lm_head`
            is unused."""

            def __init__(self, config):
                super().__init__(config)
                self.model = Qwen3VLModel(config)
                self.post_init()

            def forward(self, **kwargs):
                return self.model(**kwargs)

        _QWEN3VL_EMBED_CLASS = Qwen3VLForEmbedding
    return _QWEN3VL_EMBED_CLASS


class Qwen3VLEmbeddingEncoder(BaseMultiModalEncoder):
    """
    Qwen/Qwen3-VL-Embedding-2B encoder (drop-in replacement for GMEEncoder).

    Faithful to the model card's scripts/qwen3_vl_embedding.py: system-prompt
    instruction + user turn (image, text), last-token pooling, L2 normalisation.
    Input contract is IDENTICAL to GMEEncoder.__call__: it reads exactly
    obj['text'] and obj['image']['path'] (a missing image file becomes a blank
    white image, as in GMEEncoder._load_image), so
    train_memr1.episode_memory_env._embedding_cache_key stays valid.
    Requires transformers>=4.57 (native qwen3_vl); imports are lazy so the
    GME overlay environment (transformers 4.51.3) never touches this class.
    """

    DEFAULT_INSTRUCTION = "Represent the user's input."
    BENIGN_UNEXPECTED_PREFIXES = ("lm_head",)

    def __init__(self, config):
        super().__init__(config)
        from transformers import Qwen3VLProcessor
        from qwen_vl_utils.vision_process import process_vision_info
        self._process_vision_info = process_vision_info

        # New callers may pin the encoder to a specific local device.  Keep
        # the historical auto-CUDA behaviour when the option is absent.
        configured_device = getattr(config, 'device', None)
        if configured_device:
            self.device = torch.device(str(configured_device))

        model_name = getattr(config, 'path', '') or os.environ.get(
            'MEMENGINE_QWEN3VL_EMB_PATH', 'Qwen/Qwen3-VL-Embedding-2B')
        self.instruction = (getattr(config, 'instruction', None) or self.DEFAULT_INSTRUCTION).strip()
        if self.instruction and self.instruction[-1] not in '.!?:':
            self.instruction += '.'
        factor = 32  # patch 16 x spatial merge 2
        self.min_pixels = int(getattr(config, 'min_pixels', 4 * factor * factor))
        self.max_pixels = int(getattr(config, 'max_pixels', 1800 * factor * factor))
        self.max_length = int(getattr(config, 'max_length', 8192))
        dtype = torch.bfloat16 if self.device.type == 'cuda' else torch.float32
        local_files_only = bool(getattr(config, 'local_files_only', False))
        print(f"Loading Qwen3-VL embedding model: {model_name}")

        model_class = _qwen3vl_embedding_model_class()
        load_result = model_class.from_pretrained(
            model_name,
            dtype=dtype,
            output_loading_info=True,
            local_files_only=local_files_only,
        )
        if isinstance(load_result, tuple) and len(load_result) == 2:
            self.model, loading_info = load_result
        else:
            self.model, loading_info = load_result, None
        self.model.to(self.device).eval()
        self.processor = Qwen3VLProcessor.from_pretrained(
            model_name,
            padding_side='right',
            local_files_only=local_files_only,
        )

        named_parameters = {name for name, _ in self.model.named_parameters()}
        missing_keys = list((loading_info or {}).get('missing_keys', []))
        unexpected_keys = list((loading_info or {}).get('unexpected_keys', []))
        mismatched_keys = list((loading_info or {}).get('mismatched_keys', []))
        error_msgs = list((loading_info or {}).get('error_msgs', []))
        missing_parameters = [k for k in missing_keys if k in named_parameters]
        harmful_unexpected = [k for k in unexpected_keys if not k.startswith(self.BENIGN_UNEXPECTED_PREFIXES)]
        self.checkpoint_load_report = {
            'encoder_class': type(self).__name__,
            'model_path': model_name,
            'loading_info_available': loading_info is not None,
            'model_parameter_key_count': len(named_parameters),
            'missing_key_count': len(missing_keys),
            'missing_parameter_key_count': len(missing_parameters),
            'unexpected_key_count': len(unexpected_keys),
            'harmful_unexpected_key_count': len(harmful_unexpected),
            'mismatched_key_count': len(mismatched_keys),
            'error_message_count': len(error_msgs),
            'missing_parameter_key_examples': missing_parameters[:20],
            'unexpected_key_examples': unexpected_keys[:20],
            'mismatched_key_examples': [str(x) for x in mismatched_keys[:20]],
            'error_message_examples': [str(x) for x in error_msgs[:20]],
            'benign_unexpected_prefixes': list(self.BENIGN_UNEXPECTED_PREFIXES),
        }
        self.checkpoint_load_report['integrity_ok'] = bool(
            loading_info is not None and not missing_parameters and not harmful_unexpected
            and not mismatched_keys and not error_msgs
        )
        print(
            "Qwen3-VL embedding checkpoint load report: "
            f"integrity_ok={self.checkpoint_load_report['integrity_ok']} "
            f"parameters={len(named_parameters)} missing_parameters={len(missing_parameters)} "
            f"unexpected={len(unexpected_keys)} (harmful={len(harmful_unexpected)}) "
            f"mismatched={len(mismatched_keys)} errors={len(error_msgs)}"
        )
        if not self.checkpoint_load_report['integrity_ok']:
            raise RuntimeError(
                "Qwen3-VL embedding checkpoint did not load exactly: "
                f"{self.checkpoint_load_report}"
            )
        print(f"Qwen3-VL embedding model loaded successfully on {self.device}\n")

    # ---- inputs -------------------------------------------------------
    def _load_image(self, image_path_or_url):
        """PIL image; a missing file yields a blank white image (GME parity)."""
        final_path = image_path_or_url
        try:
            if isinstance(final_path, str) and final_path.startswith(('http://', 'https://')):
                response = requests.get(final_path, timeout=10)
                return Image.open(BytesIO(response.content)).convert('RGB')
            if not os.path.exists(final_path):
                raise FileNotFoundError(f"Image file not found: {final_path}")
            return Image.open(final_path).convert('RGB')
        except Exception as e:
            print(f"Error loading image {image_path_or_url}: {e}")
            return Image.new('RGB', (224, 224), color='white')

    def _conversation(self, text=None, image=None):
        content = []
        if image is not None:
            content.append({'type': 'image', 'image': image,
                            'min_pixels': self.min_pixels, 'max_pixels': self.max_pixels})
        if text:
            content.append({'type': 'text', 'text': text})
        if not content:
            content.append({'type': 'text', 'text': 'NULL'})
        return [
            {'role': 'system', 'content': [{'type': 'text', 'text': self.instruction}]},
            {'role': 'user', 'content': content},
        ]

    @torch.no_grad()
    def _embed(self, text=None, image=None, return_type='numpy'):
        conv = self._conversation(text, image)
        chat_text = self.processor.apply_chat_template([conv], add_generation_prompt=True, tokenize=False)
        images = None
        if image is not None:
            images, _videos, _kw = self._process_vision_info(
                [conv], image_patch_size=16, return_video_metadata=True, return_video_kwargs=True)
        inputs = self.processor(
            text=chat_text, images=images, videos=None, truncation=True, max_length=self.max_length,
            padding=True, do_resize=False, return_tensors='pt',
        )
        inputs = {k: v.to(self.device) for k, v in inputs.items()}
        outputs = self.model(**inputs)
        hidden = outputs.last_hidden_state
        mask = inputs['attention_mask']
        last = mask.shape[1] - mask.flip(dims=[1]).argmax(dim=1) - 1
        emb = hidden[torch.arange(hidden.shape[0], device=hidden.device), last]
        emb = torch.nn.functional.normalize(emb.float(), p=2, dim=-1)
        if return_type == 'numpy':
            return emb.cpu().numpy()
        return emb

    # ---- BaseMultiModalEncoder interface (GME-identical semantics) -----
    def encode_text(self, text, return_type='numpy'):
        if not text or not str(text).strip():
            text = " "
        return self._embed(text=str(text), image=None, return_type=return_type)

    def encode_image(self, image_path_or_url, return_type='numpy'):
        return self._embed(text=None, image=self._load_image(image_path_or_url), return_type=return_type)

    def encode_multimodal(self, text=None, image=None, return_type='numpy'):
        path = image.get('path') if isinstance(image, dict) else image
        if text and path:
            return self._embed(text=str(text), image=self._load_image(path), return_type=return_type)
        if text:
            return self.encode_text(text, return_type)
        if path:
            return self.encode_image(path, return_type)
        return self.encode_text(" ", return_type)

    def __call__(self, obj, return_type='numpy'):
        if isinstance(obj, str):
            return self.encode_text(obj, return_type)
        if isinstance(obj, dict):
            return self.encode_multimodal(obj.get('text', ''), obj.get('image', None), return_type)
        raise ValueError(f"Unsupported input type: {type(obj)}")
