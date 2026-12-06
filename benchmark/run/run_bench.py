import copy
import logging,json, random, string, re, sys
from unicodedata import category
from openai import OpenAI
from langchain_core.prompts import PromptTemplate
import os
BENCHMARK_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.append(BENCHMARK_DIR)
from memengine import MemoryConfig
from memengine import FUMemory, STMemory, LTMemory, GAMemory, MMMemory, NGMemory, AUGUSTUSMemory, UniversalRAGMemory, MMFUMemory
# Entity-memory schema helpers (single source: memengine.operation.memory_manager).
from memengine.operation.memory_manager import (
    normalize_images as _mm_normalize_images,
    primary_image_for_legacy as _mm_primary_image_for_legacy,
    infer_image_description as _mm_infer_image_description,
)
from memengine.utils.RetrievalTrace import write_memory_snapshot
from memengine import MemoryR1MMMemory
from default_config.DefaultMemoryConfig import DEFAULT_FUMEMORY, DEFAULT_LTMEMORY, DEFAULT_STMEMORY, DEFAULT_GAMEMORY, DEFAULT_NGMEMORY, DEFAULT_AUGUSTUSMEMORY, DEFAULT_UNIVERSALRAGMEMORY, DEFAULT_MMFUMEMORY
from default_config.DefaultMemoryR1MMMemoryConfig import DEFAULT_MEMORYR1_MMMEMORY
from default_config.DefaultMMMemoryConfig import DEFAULT_MMMEMORY
from memengine import MGMemory, RFMemory
from default_config.DefaultMemoryConfig import DEFAULT_MGMEMORY, DEFAULT_RFMEMORY
import time
from tqdm import tqdm
import os
import argparse
import base64
import warnings
import numpy as np
import torch
from transformers import Qwen2VLForConditionalGeneration, AutoProcessor
from qwen_vl_utils import process_vision_info
from rounding_retrieval import rounding_recall as _rounding_recall  # opt-in --rounding_retrieval
os.environ["TOKENIZERS_PARALLELISM"] = "false"

warnings.filterwarnings('ignore')

# Get parent directory of script location 
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))      
BENCHMARK_DIR = os.path.dirname(SCRIPT_DIR)                  
PROJECT_ROOT = os.path.dirname(BENCHMARK_DIR)                

# Define relative path constants
# MEM_GALLERY_DATA_ROOT points the runner at an alternative data tree with the
# same layout (<root>/dialog/*.json, <root>/image/<data_name>/...). Used for the
# converted external benchmarks under benchmark/data_ext/<bench>/;
# unset -> the original Mem-Gallery data/ tree.
DATA_DIR = os.environ.get("MEM_GALLERY_DATA_ROOT", "").strip() or os.path.join(PROJECT_ROOT, "data")
DIALOG_DIR = os.path.join(DATA_DIR, "dialog")
IMAGE_DIR = os.path.join(DATA_DIR, "image")

# Default result directory; evaluation/run_eval.sh passes --result_dir explicitly.
RESULT_DIR = os.path.join(BENCHMARK_DIR, "memengine", "result_debug")
# Prompts stay in the benchmark folder
PROMPT_DIR = os.path.join(BENCHMARK_DIR, "prompt")

def get_available_datasets():
    """
    Scan dialog directory to get all available dataset names

    Returns:
        list: List of dataset names (without .json suffix)
    """
    datasets = []
    if os.path.exists(DIALOG_DIR):
        for filename in os.listdir(DIALOG_DIR):
            if filename.endswith('.json'):
                # Skip result files and other special files
                if '_results_' in filename or '_evaluate_result_' in filename:
                    continue
                # Extract dataset name: extract "DatasetName" from "DatasetName.json"
                dataset_name = filename.replace('.json', '')
                datasets.append(dataset_name)
    return sorted(datasets)

# *****Add Helper functions for split/category
def normalize_point(point):
    """Normalize Mem-Gallery task category names, e.g. VS, TTL, KR."""
    return str(point or "").strip().upper()

def parse_csv_set(value):
    """
    Parse comma-separated CLI arguments such as:
        VS,TTL,KR
        FR,TR,VR,MR,CD,AR
    """
    if value is None:
        return None
    value = str(value).strip()
    if not value:
        return None
    return {normalize_point(x) for x in value.split(",") if x.strip()}

def read_split_rows(split_file):
    """
    Read either JSONL or a JSON list.

    Expected row fields can include:
        data_name
        dialog_file
        qa_index
        qa_id
        id
        question
    """
    if split_file is None:
        return []
    
    with open(split_file, "r", encoding="utf-8") as f:
        text = f.read().strip()
    
    if not text:
        return []
    
    if text.startswith("["):
        rows = json.loads(text)
        if not isinstance(rows, list):
            raise ValueError(f"Split JSON must be a list: {split_file}")
        return rows
    
    rows = []
    for line in text.splitlines():
        line = line.strip()
        if line:
            rows.append(json.loads(line))
    return rows

def split_row_data_name(row):
    """
    Recover the Mem-Gallery dialog filename stem.

    Preferred:
        data_name: Dog_Behavior_Research_Academic_Life

    Also supports:
        dialog_file: data/dialog/Dog_Behavior_Research_Academic_Life.json
    """
    for key in ("data_name", "dataset", "dialog_name"):
        value = row.get(key)
        if value:
            return os.path.splitext(os.path.basename(str(value)))[0]

    dialog_file = row.get("dialog_file") or row.get("file") or row.get("json_file")
    if dialog_file:
        return os.path.splitext(os.path.basename(str(dialog_file)))[0]

    return None

def split_row_qa_keys(row):
    """
    Build robust matching keys for a QA row.
    The best key is qa_index, but question/id are supported too.
    """
    keys = set()

    for key in ("qa_index", "qa_idx"):
        if row.get(key) is not None:
            try:
                keys.add(f"idx:{int(row[key])}")
            except Exception:
                keys.add(f"idx:{row[key]}")

    for key in ("qa_id", "id", "key"):
        if row.get(key) is not None:
            keys.add(f"id:{str(row[key])}")

    question = row.get("question")
    if question:
        keys.add(f"q:{str(question)}")

    return keys

def load_split_index(split_file):
    """
    Return:
        {
            data_name: set({"idx:0", "idx:3", ...})
        }
    """
    if split_file is None:
        return None

    rows = read_split_rows(split_file)
    index = {}

    for row in rows:
        if not isinstance(row, dict):
            continue

        data_name = split_row_data_name(row)
        if not data_name:
            continue

        keys = split_row_qa_keys(row)
        if not keys:
            keys = {"*"}

        index.setdefault(data_name, set()).update(keys)

    return index

def qa_candidate_keys(qa_idx, qa):
    keys = {f"idx:{qa_idx}"}

    for key in ("qa_id", "id", "key"):
        if qa.get(key) is not None:
            keys.add(f"id:{str(qa[key])}")

    question = qa.get("question")
    if question:
        keys.add(f"q:{str(question)}")

    return keys

def qa_is_selected(
    data_name,
    qa_idx,
    qa,
    split_index=None,
    include_points=None,
    exclude_points=None,
):
    """
    Decide whether this QA should be evaluated.

    This lets us run:
        Train: VS,TTL,KR
        Test:  FR,TR,VR,MR,CD,AR
    without rewriting the benchmark runner.
    """
    point = normalize_point(qa.get("point", qa.get("category", "")))

    if include_points is not None and point not in include_points:
        return False

    if exclude_points is not None and point in exclude_points:
        return False

    if split_index is None:
        return True

    allowed_keys = split_index.get(data_name)
    if not allowed_keys:
        return False

    if "*" in allowed_keys:
        return True

    return bool(qa_candidate_keys(qa_idx, qa) & allowed_keys)

# ***** Helper ends

# Prompt file cache
_PROMPT_CACHE = {}

def load_prompt_file(filename):
    """
    Read prompt file from prompt directory with caching mechanism

    Args:
        filename: Prompt filename (e.g., "sys_prompt.txt")

    Returns:
        str: Prompt file content, returns empty string if file does not exist
    """
    if filename in _PROMPT_CACHE:
        return _PROMPT_CACHE[filename]
    
    prompt_path = os.path.join(PROMPT_DIR, filename)
    try:
        with open(prompt_path, "r", encoding="utf-8") as f:
            content = f.read().strip()
            _PROMPT_CACHE[filename] = content
            return content
    except FileNotFoundError:
        print(f"Warning: Prompt file not found: {prompt_path}")
        _PROMPT_CACHE[filename] = ""
        return ""
    except Exception as e:
        print(f"Error loading prompt file {filename}: {e}")
        _PROMPT_CACHE[filename] = ""
        return ""

# Preload all prompt files
def _load_all_prompts():
    """Preload all prompt files when module loads"""
    prompt_files = ["sys_prompt.txt", "ar_prompt.txt", "cd_prompt.txt", "vs_prompt.txt"]
    for filename in prompt_files:
        load_prompt_file(filename)

# Execute preloading
_load_all_prompts()


# Load SystemPrompt from file
SystemPrompt = load_prompt_file("sys_prompt.txt")
if not SystemPrompt:
    # If file does not exist, use default value as fallback
    SystemPrompt = """Your task is to answer questions in a concise manner with the help of memory content.
When the question is: \"What did the charity race raise awareness for?\", you should not answer in the form of: \"The charity race raised awareness for mental health.\" Instead, it should be: \"Mental health.\", as this is more concise.
"""

TextMsgPrompt = """
The retrieved memory contents are as follows:

{memory_context}
""" 

MsgStartPromptWOMemory = """
The retrieved memory contents are as follows:

"""

MMMemoryDialoguePrompt = """
{textual_context}
image:
image_id: {image_id}
image_content:
"""


DialogueAgentPrompt = """
Your task is to answer the question about the conversation between {speaker_a} and {speaker_b} in a concise manner with the help of memory content.
Please only provide the content of the answer, without including introductory phrases like 'answer:'.
For questions that require answering a date or time, strictly follow the format and provide a specific date or time whenever possible.
Generate answers primarily concise, yet complete enough to accurately answer the questions.

The current question is as follows:
{observation} {format_constraint}
"""

DialogueAgentPromptImage = """
Here is the attached image of the question:
"""

def seed_everything(seed=42):
    random.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    print(f"Global seed set to {seed}")


def encode_image(image_path):
    """
    Encode image to base64, supports multiple path formats
    - Absolute path (use directly)
    - Relative path (resolve based on IMAGE_DIR)
    - Relative path format: ../image/DatasetName/file.jpg
    """
    # If already absolute path, use directly
    if os.path.isabs(image_path):
        final_path = image_path
    else:
        # Handle relative path "../image/DatasetName/file.jpg"
        if image_path.startswith("../image/"):
            # Extract relative path part: DatasetName/file.jpg
            rel_path = image_path.replace("../image/", "")
            final_path = os.path.join(IMAGE_DIR, rel_path)
        else:
            # Try to resolve directly based on IMAGE_DIR
            final_path = os.path.join(IMAGE_DIR, image_path)

        # Normalize path
        final_path = os.path.normpath(final_path)
    
    try:
        if not os.path.exists(final_path):
            raise FileNotFoundError(f"Image file not found: {final_path} (original path: {image_path})")
        with open(final_path, "rb") as image_file:
            encoded = base64.b64encode(image_file.read()).decode("utf-8")
            if not encoded:
                raise ValueError(f"Encoded image is empty for {final_path}")
            return encoded
    except FileNotFoundError as e:
        print(f"Error: {e}")
        raise
    except PermissionError as e:
        print(f"Error: Permission denied when reading image {final_path}: {e}")
        raise
    except Exception as e:
        print(f"Error encoding image {image_path} (tried {final_path}): {e}")
        raise


class VLMAgent():
    def __init__(
        self,
        model_name=None,
        seed=None,
        max_memory_images=10,
        min_pixels=256 * 28 * 28,
        max_pixels=1280 * 28 * 28,
    ):
        self.model_name = model_name or "Qwen/Qwen2-VL-3B-Instruct"
        self.seed = seed
        self.is_gemini = False
        # Qwen2-VL otherwise permits up to 16,384 visual tokens per image. A
        # top-10 multimodal recall can therefore exceed its 32,768-token model
        # context even when the retrieved text is short. Keep every retrieved
        # text record, but bound visual resolution and retain pixels only for
        # the highest-ranked images.
        self.max_memory_images = max_memory_images
        
        print(f"\n[INFO] Loading local model {self.model_name} directly into GPU...")
        self.model = Qwen2VLForConditionalGeneration.from_pretrained(
            self.model_name,
            torch_dtype=torch.bfloat16,
            device_map="auto",
        )
        self.processor = AutoProcessor.from_pretrained(
            self.model_name,
            use_fast=False,
            min_pixels=min_pixels,
            max_pixels=max_pixels,
        )
        print("[INFO] Model loaded successfully!\n")

    def _encode_image(self, image_path):
        """Base64 for an image path. Backends may override (e.g. to cap resolution)."""
        return encode_image(image_path)

    def run(self, message_list):
        """Processes standard OpenAI message list format into Qwen format and generates locally"""
        
        # 1. Map OpenAI format to Qwen format
        mapped_messages = []
        for msg in message_list:
            if isinstance(msg["content"], str):
                mapped_messages.append({"role": msg["role"], "content": [{"type": "text", "text": msg["content"]}]})
            else:
                new_content = []
                for item in msg["content"]:
                    if item["type"] == "text":
                        new_content.append({"type": "text", "text": item["text"]})
                    elif item["type"] == "image_url":
                        # Extract the base64 string and format it for Qwen
                        base64_str = item["image_url"]["url"]
                        new_content.append({"type": "image", "image": base64_str})
                mapped_messages.append({"role": msg["role"], "content": new_content})

        # 2. Prepare inputs for the model
        text = self.processor.apply_chat_template(
            mapped_messages, tokenize=False, add_generation_prompt=True
        )
        image_inputs, video_inputs = process_vision_info(mapped_messages)
        
        inputs = self.processor(
            text=[text],
            images=image_inputs,
            videos=video_inputs,
            padding=True,
            return_tensors="pt",
        )
        max_new_tokens = 256
        prompt_tokens = int(inputs.input_ids.shape[1])
        context_tokens = int(getattr(self.model.config, "max_position_embeddings", 32768))
        if prompt_tokens + max_new_tokens > context_tokens:
            raise ValueError(
                "Multimodal answer prompt exceeds the model context after image "
                f"resizing: {prompt_tokens} prompt + {max_new_tokens} output > "
                f"{context_tokens}. Reduce retrieval top-k or max_memory_images."
            )
        inputs = inputs.to("cuda")

        # 3. Generate the response
        if self.seed is not None:
            torch.manual_seed(self.seed)

        with torch.no_grad():
            generated_ids = self.model.generate(**inputs, max_new_tokens=max_new_tokens)
            
            # Trim the input prompt from the output
            generated_ids_trimmed = [
                out_ids[len(in_ids):] for in_ids, out_ids in zip(inputs.input_ids, generated_ids)
            ]
            
            output_text = self.processor.batch_decode(
                generated_ids_trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False
            )[0]
        
        return {'result': output_text}
    
    def fast_run_with_mm_memory(self, memory_dict_list, query_prompt, query_img=None):
        conversation_info_flow = []
        memory_image_count = 0

        # Handle empty list case
        if not memory_dict_list or len(memory_dict_list) == 0:
            # If no memory, only send query
            if query_img:
                query_img_path = query_img.get('path') if isinstance(query_img, dict) else None
                user_content = [
                    {"type": "text", "text": query_prompt},
                ]
                if query_img_path:
                    try:
                        user_content.append({"type": "text", "text": DialogueAgentPromptImage})
                        user_content.append({"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{self._encode_image(query_img_path)}"}})
                    except Exception as e:
                        print(f"Warning: Failed to encode query image at {query_img_path}: {e}. Continuing without image.")
                else:
                    # If entered if query_img branch but no path, this is a data anomaly
                    raise ValueError(f"query_img is provided but path is missing. query_img: {query_img}")
                
                response = self.run([
                    {"role": "system", "content": SystemPrompt},
                    {"role": "user", "content": user_content}
                ])
            else:
                response = self.run([
                    {"role": "system", "content": SystemPrompt},
                    {"role": "user", "content": [
                        {"type": "text", "text": query_prompt}
                    ]}
                ])
            return response.get('result', '')

        for memory_dict in memory_dict_list:
            # A memory record may carry MULTIPLE images (entity_memory_v1 `images`
            # list). Send the text once, tagged with all of its image ids, then
            # append every image's pixels so UPDATE no longer drops visual
            # evidence. Falls back to the legacy single `image` via normalize_images.
            mem_images = [img for img in _mm_normalize_images(memory_dict) if img.get('path')]
            if mem_images:
                image_ids = ", ".join(str(img.get('img_id', '')) for img in mem_images if img.get('img_id'))
                textual_content = PromptTemplate(
                    input_variables=['textual_context', 'image_id'],
                    template=MMMemoryDialoguePrompt
                ).format(
                    textual_context=memory_dict.get('text', ''),
                    image_id=image_ids,
                )
                conversation_info_flow.append({"type": "text", "text": textual_content})
                for img in mem_images:
                    if (
                        self.max_memory_images is not None
                        and memory_image_count >= self.max_memory_images
                    ):
                        continue
                    image_path = img.get('path')
                    try:
                        conversation_info_flow.append({"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{self._encode_image(image_path)}"}})
                        memory_image_count += 1
                    except FileNotFoundError:
                        # Manager-written records can cite FABRICATED image ids
                        # (the model increments past the session's real ids,
                        # e.g. D2_IMG_006 when the data ends at _005); retrieval
                        # already embeds such records with a blank-image
                        # fallback. A nonexistent file cannot be shown to the
                        # answerer under any policy — keep the record's text,
                        # skip its image, and leave real encode failures fatal.
                        print(f"Warning: memory image path does not exist, skipped: {image_path}")
                    except Exception as e:
                        raise ValueError(f"Failed to encode image at {image_path}: {e}")
            else:
                conversation_info_flow.append({"type": "text", "text": memory_dict.get('text')})
        

        if query_img:
            query_img_path = query_img.get('path') if isinstance(query_img, dict) else None
            user_content = [
                {"type": "text", "text": MsgStartPromptWOMemory},
                *conversation_info_flow,
                {"type": "text", "text": query_prompt},
            ]
            if query_img_path:
                try:
                    user_content.append({"type": "text", "text": DialogueAgentPromptImage})
                    user_content.append({"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{self._encode_image(query_img_path)}"}})
                except FileNotFoundError:
                    # Align with the two sibling query-image sites, which
                    # warn-and-continue on a missing file: answer from text.
                    print(f"Warning: query image path does not exist, skipped: {query_img_path}")
                except Exception as e:
                    raise ValueError(f"Failed to encode query image at {query_img_path}: {e}")
            else:
                # If entered if query_img branch but no path, this is a data anomaly
                raise ValueError(f"query_img is provided but path is missing. query_img: {query_img}")
            
            response = self.run([
                {"role": "system", "content": SystemPrompt},
                {"role": "user", "content": user_content}
            ])
        else:
            response = self.run([
                {"role": "system", "content": SystemPrompt},
                {"role": "user", "content": [
                    {"type": "text", "text": MsgStartPromptWOMemory},
                    *conversation_info_flow,
                    {"type": "text", "text": query_prompt}
                ]}
            ])
        return response.get('result', '')

    def fast_run_with_textual_memory(self, text_memory_prompt, query_prompt, query_img=None):
        if query_img:
            query_img_path = query_img.get('path') if isinstance(query_img, dict) else None
            user_content = [
                {"type": "text", "text": text_memory_prompt},
                {"type": "text", "text": query_prompt},
            ]
            if query_img_path:
                try:
                    user_content.append({"type": "text", "text": DialogueAgentPromptImage})
                    user_content.append({"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{self._encode_image(query_img_path)}"}})
                except Exception as e:
                    print(f"Warning: Failed to encode query image at {query_img_path}: {e}. Continuing without image.")
            else:
                # If entered if query_img branch but no path, this is a data anomaly
                raise ValueError(f"query_img is provided but path is missing. query_img: {query_img}")
            
            response = self.run([
                {"role": "system", "content": SystemPrompt},
                {"role": "user", "content": user_content}
            ])
        else:
            response = self.run([
                {"role": "system", "content": SystemPrompt},
                {"role": "user", "content": [
                    {"type": "text", "text": text_memory_prompt},
                    {"type": "text", "text": query_prompt}
                ]}
            ])
        return response.get('result', '')


def resolve_image_path(image_path):
    """Same path resolution as encode_image, without reading the file."""
    if os.path.isabs(image_path):
        return image_path
    if image_path.startswith("../image/"):
        return os.path.normpath(os.path.join(IMAGE_DIR, image_path.replace("../image/", "")))
    return os.path.normpath(os.path.join(IMAGE_DIR, image_path))


class OllamaVLMAgent(VLMAgent):
    """
    Answer agent served by a local Ollama instance (native /api/chat).

    Prompt construction is inherited unchanged from VLMAgent (same system prompt,
    memory rendering, question prompt, format constraints). Differences that are
    intrinsic to the API:
      * Ollama cannot interleave images inside one message; each image CLOSES the
        message it belongs to, so "image_id: X / image_content:" text and its
        pixels always share one message (binding preserved by adjacency).
      * thinking is controlled explicitly (`think`); the model's thinking text is
        returned separately by Ollama and never enters the answer. An EMPTY answer
        under think=True (thinking exhausted num_predict) is retried once with
        think=False and flagged (`think_fallback`).
      * images larger than `image_max_pixels` are downscaled client-side to the
        same budget the local Qwen2-VL processor used (max_pixels), so both
        answerers see comparable resolution and the context cannot explode
        (dataset p90 image is ~7 MP).
    """

    def __init__(
        self,
        model_name,
        base_url,
        think=False,
        max_tokens=256,
        fallback_max_tokens=256,
        num_ctx=32768,
        image_max_pixels=1280 * 28 * 28,
        timeout=600,
        temperature=0.0,
        seed=None,
        max_memory_images=10,
        keep_alive="2h",
        empty_retry_without_think=True,
        debug_dump_path=None,
    ):
        # Deliberately NOT calling VLMAgent.__init__ (no local model load).
        self.model_name = model_name
        self.base_url = str(base_url).rstrip("/")
        self.think = bool(think)
        self.max_tokens = int(max_tokens)
        self.fallback_max_tokens = int(fallback_max_tokens)
        self.num_ctx = int(num_ctx)
        self.image_max_pixels = int(image_max_pixels) if image_max_pixels else None
        self.timeout = float(timeout)
        self.temperature = float(temperature)
        self.seed = seed
        self.max_memory_images = max_memory_images
        self.keep_alive = keep_alive
        self.empty_retry_without_think = bool(empty_retry_without_think)
        self.debug_dump_path = debug_dump_path
        self.is_gemini = False
        self.last_call_info = {}
        self.call_stats = {
            "calls": 0, "empty_content": 0, "think_fallbacks": 0, "length_stops": 0,
            "errors": 0, "images_sent": 0, "images_downscaled": 0,
            "prompt_tokens_total": 0, "eval_tokens_total": 0, "thinking_chars_total": 0,
            "max_prompt_tokens": 0,
        }
        self._debug_dumped = False
        self._probe_server()

    # ---- server ----------------------------------------------------------
    def _probe_server(self):
        import requests
        r = requests.get(f"{self.base_url}/api/tags", timeout=30)
        r.raise_for_status()
        names = {m.get("name") for m in r.json().get("models", [])}
        if self.model_name not in names and f"{self.model_name}:latest" not in names:
            raise RuntimeError(
                f"Ollama at {self.base_url} does not list model {self.model_name!r}; "
                f"available: {sorted(n for n in names if n)}"
            )
        print(f"[INFO] Ollama answerer: model={self.model_name} think={self.think} "
              f"num_ctx={self.num_ctx} num_predict={self.max_tokens} "
              f"image_max_pixels={self.image_max_pixels} base_url={self.base_url}")

    def _post_chat(self, payload):
        import requests
        last_err = None
        delay = 2.0
        for attempt in range(4):
            try:
                r = requests.post(f"{self.base_url}/api/chat", json=payload, timeout=self.timeout)
                if r.status_code >= 500:
                    raise RuntimeError(f"HTTP {r.status_code}: {r.text[:300]}")
                r.raise_for_status()
                return r.json()
            except Exception as e:  # connection reset / timeout / 5xx
                last_err = e
                print(f"Warning: Ollama call failed (attempt {attempt + 1}/4): {e}")
                time.sleep(delay)
                delay *= 2
        self.call_stats["errors"] += 1
        raise RuntimeError(f"Ollama call failed after retries: {last_err}")

    # ---- images ----------------------------------------------------------
    def _encode_image(self, image_path):
        final_path = resolve_image_path(image_path)
        if not os.path.exists(final_path):
            raise FileNotFoundError(f"Image file not found: {final_path} (original path: {image_path})")
        self.call_stats["images_sent"] += 1
        # ALWAYS normalize through PIL -> RGB -> JPEG. The dataset contains
        # WebP files with .jpg extensions (e.g. AI_Robotics D11_IMG_001.jpg);
        # raw pass-through of those crashed the Ollama answerer with
        # HTTP 500 "image: unknown format" (GRPO run 12738838). PIL decodes
        # them fine; a file PIL cannot decode is treated like a missing file
        # (warn-and-skip path in the callers).
        from PIL import Image
        import io
        try:
            with Image.open(final_path) as im:
                w, h = im.size
                if self.image_max_pixels and w * h > self.image_max_pixels:
                    scale = (self.image_max_pixels / float(w * h)) ** 0.5
                    im = im.resize((max(1, int(w * scale)), max(1, int(h * scale))), Image.LANCZOS)
                    self.call_stats["images_downscaled"] += 1
                buf = io.BytesIO()
                im.convert("RGB").save(buf, format="JPEG", quality=92)
        except FileNotFoundError:
            raise
        except Exception as e:
            raise FileNotFoundError(
                f"Image file undecodable, skipped like a missing file: {final_path} ({type(e).__name__}: {e})"
            )
        return base64.b64encode(buf.getvalue()).decode("utf-8")

    # ---- message conversion ---------------------------------------------
    @staticmethod
    def _to_ollama_messages(message_list):
        out = []
        for msg in message_list:
            role = msg["role"]
            content = msg["content"]
            if isinstance(content, str):
                out.append({"role": role, "content": content})
                continue
            text_buf = []
            for item in content:
                if item["type"] == "text":
                    text_buf.append(item["text"])
                elif item["type"] == "image_url":
                    url = item["image_url"]["url"]
                    b64 = url.split("base64,", 1)[1] if "base64," in url else url
                    # the image closes the message it belongs to
                    out.append({"role": role, "content": "".join(text_buf), "images": [b64]})
                    text_buf = []
            if text_buf:
                out.append({"role": role, "content": "".join(text_buf)})
        return out

    @staticmethod
    def _clean_answer(text):
        if not text:
            return ""
        text = re.sub(r"<think>.*?</think>", "", text, flags=re.S)
        text = re.sub(r"^\s*</?think>\s*", "", text)
        return text.strip()

    def _maybe_debug_dump(self, payload):
        if self._debug_dumped or not self.debug_dump_path:
            return
        redacted = json.loads(json.dumps(payload))
        for m in redacted["messages"]:
            if "images" in m:
                m["images"] = [f"<base64 {len(x)} chars>" for x in m["images"]]
        with open(self.debug_dump_path, "w", encoding="utf-8") as fh:
            json.dump(redacted, fh, ensure_ascii=False, indent=2)
        self._debug_dumped = True

    # ---- generation ------------------------------------------------------
    def _chat(self, msgs, think, num_predict):
        options = {"temperature": self.temperature, "num_ctx": self.num_ctx, "num_predict": int(num_predict)}
        if self.seed is not None:
            options["seed"] = int(self.seed)
        payload = {
            "model": self.model_name,
            "messages": msgs,
            "stream": False,
            "think": bool(think),
            "options": options,
            "keep_alive": self.keep_alive,
        }
        self._maybe_debug_dump(payload)
        resp = self._post_chat(payload)
        message = resp.get("message") or {}
        content = self._clean_answer(message.get("content") or "")
        thinking = message.get("thinking") or ""
        info = {
            "think": bool(think),
            "done_reason": resp.get("done_reason"),
            "prompt_tokens": resp.get("prompt_eval_count"),
            "eval_tokens": resp.get("eval_count"),
            "thinking_chars": len(thinking),
            "raw_content_chars": len(message.get("content") or ""),
        }
        return content, info

    def run(self, message_list):
        self.last_call_info = {}
        msgs = self._to_ollama_messages(message_list)
        content, info = self._chat(msgs, self.think, self.max_tokens)
        info["think_fallback"] = False
        if not content and self.think and self.empty_retry_without_think:
            self.call_stats["think_fallbacks"] += 1
            content, info2 = self._chat(msgs, False, self.fallback_max_tokens)
            info2["think_fallback"] = True
            info2["first_attempt"] = info
            info = info2
        st = self.call_stats
        st["calls"] += 1
        if not content:
            st["empty_content"] += 1
        if info.get("done_reason") == "length":
            st["length_stops"] += 1
        st["prompt_tokens_total"] += int(info.get("prompt_tokens") or 0)
        st["eval_tokens_total"] += int(info.get("eval_tokens") or 0)
        st["thinking_chars_total"] += int(info.get("thinking_chars") or 0)
        st["max_prompt_tokens"] = max(st["max_prompt_tokens"], int(info.get("prompt_tokens") or 0))
        if int(info.get("prompt_tokens") or 0) >= int(0.97 * self.num_ctx):
            print(f"Warning: prompt_eval_count {info.get('prompt_tokens')} is at the num_ctx "
                  f"limit {self.num_ctx}; Ollama may have truncated the prompt.")
        self.last_call_info = info
        return {"result": content}


class VLLMOpenAIAnswerAgent(VLMAgent):
    """Frozen BF16 reward scorer served by the standard vLLM OpenAI API.

    Prompt assembly and image normalization remain byte-identical to the
    H-step direct-vLLM scorer; only the transport moves to a dedicated GPU.
    This backend deliberately has no Ollama compatibility or fallback path.
    """

    _CHAT_BOUNDARY_RE = re.compile(
        r"<\|(?:endoftext|im_start|im_end|eot_id|start_header_id|end_header_id|end)\|>",
        flags=re.I,
    )

    def __init__(
        self,
        model_name,
        base_url,
        think=False,
        max_tokens=256,
        num_ctx=32768,
        image_max_pixels=1280 * 28 * 28,
        timeout=600,
        temperature=0.0,
        top_p=1.0,
        seed=None,
        max_memory_images=10,
        stop_sequences=None,
        strict_output_contract=True,
        debug_dump_path=None,
    ):
        if think:
            raise ValueError("vllm-openai reward scorer requires think=False")
        if int(num_ctx) != 32768:
            raise ValueError("vllm-openai reward scorer requires num_ctx=32768")
        if int(max_tokens) != 256:
            raise ValueError("vllm-openai reward scorer requires max_tokens=256")
        if float(temperature) != 0.0 or float(top_p) != 1.0:
            raise ValueError("vllm-openai reward scorer requires temperature=0/top_p=1")
        if int(seed if seed is not None else -1) != 42:
            raise ValueError("vllm-openai reward scorer requires seed=42")
        if not strict_output_contract:
            raise ValueError("vllm-openai reward scorer requires strict output extraction")
        self.model_name = str(model_name)
        root = str(base_url).rstrip("/")
        self.base_url = root if root.endswith("/v1") else root + "/v1"
        self.think = False
        self.max_tokens = 256
        self.num_ctx = 32768
        self.image_max_pixels = int(image_max_pixels)
        self.timeout = float(timeout)
        self.temperature = 0.0
        self.top_p = 1.0
        self.seed = 42
        self.max_memory_images = int(max_memory_images)
        self.stop_sequences = list(stop_sequences or [])
        self.strict_output_contract = True
        self.debug_dump_path = debug_dump_path
        self.is_gemini = False
        self.last_call_info = {}
        self.call_stats = {
            "calls": 0,
            "empty_content": 0,
            "length_stops": 0,
            "control_token_outputs": 0,
            "unclosed_thinking": 0,
            "errors": 0,
            "images_sent": 0,
            "images_downscaled": 0,
            "prompt_tokens_total": 0,
            "eval_tokens_total": 0,
            "max_prompt_tokens": 0,
        }
        import requests

        self._session = requests.Session()
        self._session.trust_env = False
        self._debug_dumped = False
        self._probe_server()

    def _probe_server(self):
        response = self._session.get(f"{self.base_url}/models", timeout=30)
        response.raise_for_status()
        models = {
            str(row.get("id"))
            for row in (response.json().get("data") or [])
            if isinstance(row, dict) and row.get("id")
        }
        if self.model_name not in models:
            raise RuntimeError(
                f"vLLM OpenAI server does not expose selected model "
                f"{self.model_name!r}; available={sorted(models)}"
            )
        print(
            f"[INFO] vLLM OpenAI reward scorer: model={self.model_name} "
            f"think=False num_ctx={self.num_ctx} max_tokens={self.max_tokens} "
            f"image_max_pixels={self.image_max_pixels} base_url={self.base_url}"
        )

    def _encode_image(self, image_path):
        # Same deterministic RGB/JPEG/downscale path used by the audited H-step
        # direct-vLLM scorer.
        return OllamaVLMAgent._encode_image(self, image_path)

    @classmethod
    def _clean_strict_single_turn(cls, text):
        raw = str(text or "")
        boundary = cls._CHAT_BOUNDARY_RE.search(raw)
        if boundary:
            raw = raw[:boundary.start()]
        raw = re.sub(r"<think>.*?</think>", "", raw, flags=re.S | re.I)
        unclosed_thinking = bool(re.search(r"<think>", raw, flags=re.I))
        if unclosed_thinking:
            cleaned = ""
        else:
            cleaned = re.sub(r"</?think>", "", raw, flags=re.I).strip()
        return cleaned, {
            "control_token_truncated": boundary is not None,
            "control_token_present": boundary is not None,
            "unclosed_thinking": unclosed_thinking,
        }

    def _maybe_debug_dump(self, payload):
        if self._debug_dumped or not self.debug_dump_path:
            return
        redacted = copy.deepcopy(payload)
        for message in redacted.get("messages", []):
            content = message.get("content")
            if isinstance(content, list):
                for item in content:
                    if item.get("type") == "image_url":
                        url = str((item.get("image_url") or {}).get("url") or "")
                        item["image_url"] = {"url": f"<data-url {len(url)} chars>"}
        with open(self.debug_dump_path, "w", encoding="utf-8") as handle:
            json.dump(redacted, handle, ensure_ascii=False, indent=2)
        self._debug_dumped = True

    def _post_chat(self, payload):
        last_error = None
        delay = 2.0
        for attempt in range(4):
            try:
                response = self._session.post(
                    f"{self.base_url}/chat/completions",
                    json=payload,
                    timeout=self.timeout,
                )
                if response.status_code >= 500:
                    raise RuntimeError(
                        f"HTTP {response.status_code}: {response.text[:300]}"
                    )
                response.raise_for_status()
                return response.json()
            except Exception as error:
                last_error = error
                if attempt == 3:
                    break
                time.sleep(delay)
                delay *= 2.0
        self.call_stats["errors"] += 1
        raise RuntimeError(f"vLLM OpenAI scorer failed after retries: {last_error}")

    def run(self, message_list):
        payload = {
            "model": self.model_name,
            "messages": message_list,
            "n": 1,
            "temperature": 0.0,
            "top_p": 1.0,
            "max_tokens": 256,
            "seed": 42,
            "chat_template_kwargs": {
                "enable_thinking": False,
                "reasoning_effort": "medium",
            },
        }
        if self.stop_sequences:
            payload["stop"] = list(self.stop_sequences)
        self._maybe_debug_dump(payload)
        started = time.perf_counter()
        value = self._post_chat(payload)
        choices = value.get("choices") or []
        if len(choices) != 1 or not isinstance(choices[0], dict):
            raise RuntimeError("vLLM OpenAI scorer returned an invalid choice list")
        choice = choices[0]
        message = choice.get("message") or {}
        raw = message.get("content") or ""
        if not isinstance(raw, str):
            raise RuntimeError("vLLM OpenAI scorer returned non-text assistant content")
        content, clean_info = self._clean_strict_single_turn(raw)
        usage = value.get("usage") or {}
        info = {
            "backend": "vllm-openai-bfloat16",
            "model": self.model_name,
            "think": False,
            "finish_reason": choice.get("finish_reason"),
            "prompt_tokens": int(usage.get("prompt_tokens") or 0),
            "eval_tokens": int(usage.get("completion_tokens") or 0),
            "raw_content_chars": len(raw),
            "latency_seconds": time.perf_counter() - started,
            **clean_info,
        }
        self.last_call_info = info
        stats = self.call_stats
        stats["calls"] += 1
        stats["empty_content"] += int(not content)
        stats["length_stops"] += int(choice.get("finish_reason") == "length")
        stats["control_token_outputs"] += int(clean_info["control_token_present"])
        stats["unclosed_thinking"] += int(clean_info["unclosed_thinking"])
        stats["prompt_tokens_total"] += info["prompt_tokens"]
        stats["eval_tokens_total"] += info["eval_tokens"]
        stats["max_prompt_tokens"] = max(
            stats["max_prompt_tokens"], info["prompt_tokens"]
        )
        return {"result": content}


def load_memory_bank_snapshot(memory_agent, snapshot_path, data_name=None, memory_name=None):
    """
    Rebuild a memory bank from a frozen final-bank JSON (written by
    write_memory_snapshot) instead of re-running the manager. run_bench answers
    every QA against the FINAL bank, so restoring it reproduces the read side.
    Manager-controlled stores are rebuilt through their own
    _rebuild_storage_and_retrieval (bypasses the manager entirely).
    """
    with open(snapshot_path, "r", encoding="utf-8") as fh:
        payload = json.load(fh)
    if isinstance(payload, dict):
        records = payload.get("records")
        meta = payload.get("metadata") or {}
        expected_id = payload.get("snapshot_id")
    else:
        records, meta, expected_id = payload, {}, None
    if not isinstance(records, list) or not records:
        raise ValueError(f"Snapshot {snapshot_path} has no records")
    if data_name and meta.get("data_name") and meta.get("data_name") != data_name:
        raise ValueError(
            f"Snapshot {snapshot_path} was built for data_name={meta.get('data_name')!r}, "
            f"not {data_name!r}"
        )
    if memory_name and meta.get("memory_name") and meta.get("memory_name") != memory_name:
        raise ValueError(
            f"Snapshot {snapshot_path} was built for memory_name={meta.get('memory_name')!r}, "
            f"not {memory_name!r}"
        )

    store_op = getattr(memory_agent.memory, "store_op", None)
    t0 = time.time()
    if store_op is not None and hasattr(store_op, "_rebuild_storage_and_retrieval") and hasattr(store_op, "records"):
        store_op.records = copy.deepcopy(records)
        if hasattr(store_op, "_session_buffer"):
            store_op._session_buffer = []
            store_op._session_buffer_id = None
        store_op._rebuild_storage_and_retrieval()
    else:
        for record in records:
            rec = copy.deepcopy(record)
            rec.pop("counter_id", None)
            memory_agent.memory.store_op(rec)

    rebuilt = memory_agent.memory.storage.get_all_memory_in_order()
    if len(rebuilt) != len(records):
        raise RuntimeError(
            f"Snapshot reload mismatch: {len(rebuilt)} records in storage vs {len(records)} in {snapshot_path}"
        )
    snapshot_id_match = None
    try:
        from memengine.utils.RetrievalTrace import memory_bank_snapshot_id, json_safe as _json_safe
        rebuilt_id = memory_bank_snapshot_id(_json_safe(list(rebuilt)))
        snapshot_id_match = (rebuilt_id == expected_id) if expected_id else None
        if snapshot_id_match is False:
            print(f"Warning: rebuilt bank snapshot_id {rebuilt_id} != stored {expected_id} "
                  f"(record contents may differ in runtime keys; retrieval uses text+image only).")
    except Exception as e:
        print(f"Warning: could not verify snapshot id: {e}")
    return {
        "snapshot_path": os.path.abspath(snapshot_path),
        "record_count": len(records),
        "snapshot_id": expected_id,
        "snapshot_id_match": snapshot_id_match,
        "rebuild_seconds": time.time() - t0,
        "source_metadata": meta,
    }


# ----- Dialogue Agent -----
class DialogueAgent():
    def __init__(
        self,
        memory_name,
        DialogueAgentMemoryConfig,
        model_name=None,
        seed=None,
        max_memory_images=10,
        answer_backend="local",
        answer_config=None,
        rounding_config=None,
    ):
        answer_config = dict(answer_config or {})
        # Opt-in rounding-retrieval (round grouping + image join); None = default recall path.
        self.rounding_config = dict(rounding_config) if rounding_config else None
        self._rounding_index_cache = {}
        self.last_rounding_stats = None
        if answer_backend == "ollama":
            self.vlm = OllamaVLMAgent(
                model_name=answer_config.get("model") or model_name,
                base_url=answer_config.get("base_url") or "http://127.0.0.1:11434",
                think=answer_config.get("think", False),
                max_tokens=answer_config.get("max_tokens", 256),
                fallback_max_tokens=answer_config.get("fallback_max_tokens", 256),
                num_ctx=answer_config.get("num_ctx", 32768),
                image_max_pixels=answer_config.get("image_max_pixels", 1280 * 28 * 28),
                timeout=answer_config.get("timeout", 600),
                temperature=answer_config.get("temperature", 0.0),
                seed=seed,
                max_memory_images=max_memory_images,
                debug_dump_path=answer_config.get("debug_dump_path"),
            )
        elif answer_backend == "vllm-openai":
            self.vlm = VLLMOpenAIAnswerAgent(
                model_name=answer_config.get("model") or model_name,
                base_url=answer_config.get("base_url") or "http://127.0.0.1:8000/v1",
                think=answer_config.get("think", False),
                max_tokens=answer_config.get("max_tokens", 256),
                num_ctx=answer_config.get("num_ctx", 32768),
                image_max_pixels=answer_config.get("image_max_pixels", 1280 * 28 * 28),
                timeout=answer_config.get("timeout", 600),
                temperature=answer_config.get("temperature", 0.0),
                top_p=answer_config.get("top_p", 1.0),
                seed=seed,
                max_memory_images=max_memory_images,
                stop_sequences=answer_config.get("stop_sequences"),
                strict_output_contract=answer_config.get("strict_output_contract", True),
                debug_dump_path=answer_config.get("debug_dump_path"),
            )
        elif answer_backend == "local":
            self.vlm = VLMAgent(
                model_name=model_name,
                seed=seed,
                max_memory_images=max_memory_images,
            )
        else:
            raise ValueError(f"Unsupported answer_backend: {answer_backend}")
        self.answer_backend = answer_backend
        self.memory_name = memory_name
        self.memory = eval(memory_name)(MemoryConfig(DialogueAgentMemoryConfig))
        
        # Get is_multimodal attribute from config, provide default value for backward compatibility
        self.is_multimodal = DialogueAgentMemoryConfig.get('is_multimodal', False)
    
    def reset(self):
        self.memory.reset()
    
    def memory_store(self, message_dict):
        if self.is_multimodal:
            # Multimodal memory: store original image, not caption
            self.memory.store(message_dict)
        else:
            # Textual memory: always use caption (convert image to caption text)
            text_str = message_dict.get('text', '') if isinstance(message_dict, dict) else message_dict
            # Safely get image info
            image_info = message_dict.get('image')
            if image_info:
                img_id = image_info.get('img_id', '') if isinstance(image_info, dict) else ''
                img_caption = image_info.get('caption', '') if isinstance(image_info, dict) else ''
                if img_id or img_caption:
                    text_str += '\nimage:' + '\nimage_id: ' + str(img_id) + '\nimage_caption: ' + str(img_caption)
            if isinstance(message_dict, dict):
                message_dict['text'] = text_str
            self.memory.store(message_dict)

    def memory_recall(self, observation, observation_image=None):
        if self.is_multimodal:
            observation_dict = {
                'text': observation,
                'image': observation_image
            }
            if self.rounding_config:
                result, stats = _rounding_recall(
                    self.memory, observation_dict,
                    topk_rounds=self.rounding_config["topk_rounds"],
                    candidate_topk=self.rounding_config["candidate_topk"],
                    image_join=self.rounding_config.get("image_join", True),
                    index_cache=self._rounding_index_cache,
                )
                self.last_rounding_stats = stats
                return result
            return self.memory.recall(observation_dict)
        else:
            # For non-multimodal memory, add caption if observation_image has one, otherwise skip
            if observation_image:
                caption = observation_image.get('caption')
                if caption:
                    observation += '\nquestion\'s image:' + '\nimage_caption: ' + caption
            return self.memory.recall(observation)

    def response(self, memory_result, observation, speaker_a, speaker_b, observation_image=None, format_constraint=None):
        # Handle different types of memory return
        memory_context = memory_result

        # Build format constraint string (if any)
        format_constraint_str = ""
        if format_constraint:
            format_constraint_str = "\n\n" + format_constraint
        
        query_prompt = PromptTemplate(
                    input_variables=['observation', 'speaker_a', 'speaker_b', 'format_constraint'],
                    template= DialogueAgentPrompt,
                ).format(observation = observation, speaker_a = speaker_a, speaker_b = speaker_b, format_constraint = format_constraint_str)

        if self.is_multimodal:
            res = self.vlm.fast_run_with_mm_memory(memory_context, query_prompt, observation_image)
        else:
            # Other caption-based memories use textual memory
            text_memory_prompt = PromptTemplate(
                input_variables=['memory_context'],
                    template= TextMsgPrompt,
                ).format(memory_context = memory_context)
            res = self.vlm.fast_run_with_textual_memory(text_memory_prompt, query_prompt, observation_image)
        return res


def process_conversation(conversation_data, data_dir=None, character_profile=None):
    """
    Process conversation data into memory system format.
    Handles both text-only and image-containing messages.
    Data format has separate 'user' and 'assistant' fields, and uses 'image_caption'.
    """
    if data_dir is None:
        data_dir = DATA_DIR
    
    processed = []
    # Dynamically set speaker_a based on character_profile
    if character_profile and character_profile.get("name"):
        speaker_a = f"user ({character_profile.get('name')})"
    else:
        speaker_a = "user"
    # Optional override for human-human dialogues (e.g. LoCoMo): the converter
    # sets character_profile["speaker_b_label"] such as "friend (Melanie)".
    speaker_b = (character_profile or {}).get("speaker_b_label") or "assistant"

    # Data has multi_session_dialogues as a list
    for session_idx, session_data in enumerate(conversation_data):
        session_id = session_data.get("session_id", "")
        session_date = session_data.get("date", "")
        dialogues = session_data.get("dialogues", [])

        for local_turn, dialog in enumerate(dialogues):
            # Collect user and assistant information
            user_text = dialog.get('user', '')
            assistant_text = dialog.get('assistant', '')

            # If both are empty, skip
            if not user_text and not assistant_text:
                continue

            # Merge text content
            text_parts = []
            if user_text:
                text_parts.append(f'{speaker_a}: {user_text}')
            if assistant_text:
                text_parts.append(f'{speaker_b}: {assistant_text}')

            combined_text = '\n'.join(text_parts)

            dialogue_id = dialog.get('round', '')
            # turn_index: per-session round ordinal (from the "Dk:t" suffix when
            # present, else the in-session loop position). observation_index: the
            # GLOBAL position in `processed` (assigned at append time below).
            turn_index = local_turn
            if isinstance(dialogue_id, str) and ":" in dialogue_id:
                suffix = dialogue_id.split(":")[-1]
                if suffix.lstrip("-").isdigit():
                    turn_index = int(suffix)
            observation_index = len(processed)

            # Resolve the (single) image to an absolute path, if any.
            legacy_image = None
            if "input_image" in dialog and dialog["input_image"]:
                img_list = dialog["input_image"]
                img_caption = dialog.get("image_caption", [])
                img_id_list = dialog.get("image_id", [])
                if img_list and len(img_list) > 0:
                    try:
                        img_path = img_list[0]
                        if not os.path.isabs(img_path):
                            if img_path.startswith("../image/"):
                                full_img_path = os.path.join(IMAGE_DIR, img_path.replace("../image/", ""))
                            else:
                                full_img_path = os.path.join(data_dir, img_path)
                        else:
                            full_img_path = img_path
                        img_id = img_id_list[0] if img_id_list and len(img_id_list) > 0 else ""
                        caption = img_caption[0] if img_caption and len(img_caption) > 0 else ""
                        legacy_image = {'path': full_img_path, 'caption': caption, 'img_id': img_id}
                    except (IndexError, TypeError, AttributeError) as e:
                        print(f"Warning: Failed to process image in dialog {dialogue_id}: {e}. Storing without image.")
                        legacy_image = None

            # Build the canonical `images` list from the (legacy) single image.
            if legacy_image is not None:
                caption = legacy_image.get('caption', '') or ''
                desc, desc_src = _mm_infer_image_description(caption, combined_text)
                images = [{
                    'img_id': legacy_image.get('img_id', ''),
                    'path': legacy_image.get('path', ''),
                    'caption': caption,
                    'description': desc,
                    'description_source': desc_src,
                    'source_dialogue_id': dialogue_id,
                    'source_turn_index': turn_index,
                    'source_observation_index': observation_index,
                    'timestamp': session_date,
                    'image_index_in_observation': 0,
                    'role': 'primary',
                }]
            else:
                images = []

            metadata = {
                'session_id': session_id,
                'observation_index': observation_index,
                'dialogue_id': dialogue_id,
                'turn_index': turn_index,
                'timestamp': session_date,
                'source': 'multi_session_dialogues',
            }

            record = {
                'text': combined_text,
                'metadata': metadata,
                'images': images,
                # Temporary backward-compatibility fields (GME/CLIP encoder, the
                # MMMemory answer path, and the original episode pipeline all read
                # these). primary_image_for_legacy reduces `images` to one dict.
                'image': _mm_primary_image_for_legacy({'images': images}),
                'timestamp': session_date,
                'dialogue_id': dialogue_id,
                'turn_index': turn_index,
                'observation_index': observation_index,
            }
            processed.append(record)

    return processed


def get_timestamp():
    return time.strftime("%Y-%m-%d %H:%M:%S", time.localtime())


def run_mm_bench(
    llm_name,
    memory_name,
    DialogueAgentMemoryConfig,
    data_name,
    save_results,
    save_efficiency,
    eval_retrieval_metrics=False,
    eval_topk=5,
    model_name=None,
    seed=None,
    split_index=None,
    include_points=None,
    exclude_points=None,
    max_qas=None,
    retrieval_trace_file=None,
    memory_snapshot_dir=None,
    require_gme=False,
    retrieval_mode="original_gme",
    required_encoder_class="GMEEncoder",
    manager_retrieval_mode=None,
    answer_retrieval_mode=None,
    retrieval_image_safety_cap=5,
    retrieval_image_single_cap=3,
    retrieval_query_image_cap=3,
    require_planner=False,
    planner_model=None,
    planner_base_url=None,
    planner_api_key=None,
    load_memory_snapshot=None,
    answer_backend="local",
    answer_config=None,
    rounding_retrieval=False,
    rounding_topk=None,
    rounding_candidate_topk=None,
    rounding_image_join=True,
):
    # Format data_name: replace underscore with empty string for file naming (dog_1 -> dog1)
    data_name_underscore = data_name
    
    # Determine memory type: textual memory uses caption, multimodal memory uses original image
    is_multimodal = DialogueAgentMemoryConfig.get('is_multimodal', False)

    output_file = os.path.join(
        RESULT_DIR,
        llm_name,
        memory_name,
        f"{data_name_underscore}_results.json"
    )

    # Extract directory path
    output_dir = os.path.dirname(output_file)

    # Create directory if it does not exist
    # Array tasks for different dialogues can enter this block concurrently.
    # exist_ok avoids a harmless check-then-create race on their shared result
    # directory without changing or overwriting any result file.
    os.makedirs(output_dir, exist_ok=True)

    # Load dataset
    json_filename = f"{data_name}.json"
    json_path = os.path.join(DIALOG_DIR, json_filename)
    
    try:
        with open(json_path, "r", encoding="utf-8") as f:
            dataset = json.load(f)
        print(f"Loaded {json_filename} dataset from {json_path}")
    except FileNotFoundError:
        print(f"Can't find {json_path}")
        return
    except Exception as e:
        print(f"Error loading dataset: {e}")
        return
    
    results = []

    manager_retrieval_mode = manager_retrieval_mode or retrieval_mode
    answer_retrieval_mode = answer_retrieval_mode or retrieval_mode
    valid_retrieval_modes = {"original_gme", "planner_gme", "hybrid_gme"}
    for label, value in (
        ("manager_retrieval_mode", manager_retrieval_mode),
        ("answer_retrieval_mode", answer_retrieval_mode),
    ):
        if value not in valid_retrieval_modes:
            raise ValueError(
                f"Unsupported {label}={value!r}; expected one of "
                f"{sorted(valid_retrieval_modes)}"
            )

    # Work on a per-run copy because imported default configs are module-level
    # dictionaries and a process may evaluate more than one dataset.
    DialogueAgentMemoryConfig = copy.deepcopy(DialogueAgentMemoryConfig)
    retrieval_config = DialogueAgentMemoryConfig.get("multimodal_retrieval")
    if isinstance(retrieval_config, dict):
        selected_modes = {
            manager_retrieval_mode,
            answer_retrieval_mode,
        }
        use_hybrid = "hybrid_gme" in selected_modes
        use_planner = "planner_gme" in selected_modes
        use_query_planner = use_hybrid or use_planner
        if use_hybrid:
            retrieval_config["method"] = "HybridGMERetrieval"
        elif use_planner:
            retrieval_config["method"] = "PlannerGMERetrieval"
        else:
            retrieval_config["method"] = "MultiModalRetrieval"
        retrieval_config["manager_retrieval_mode"] = manager_retrieval_mode
        retrieval_config["answer_retrieval_mode"] = answer_retrieval_mode
        # Retrieval-only settings. They do not alter stored memory records.
        retrieval_config["safety_max_images"] = max(
            0, int(retrieval_image_safety_cap)
        )
        retrieval_config["query_image_max_images"] = max(
            0, int(retrieval_query_image_cap)
        )
        retrieval_config["single_image_max_images"] = max(
            0, int(retrieval_image_single_cap)
        )
        if require_planner and not use_query_planner:
            raise ValueError(
                "--require_planner requires at least one planner_gme or "
                "hybrid_gme context"
            )
        if use_query_planner:
            retrieval_config["planner_required"] = bool(require_planner)
            retrieval_config["planner_model"] = (
                planner_model
                or os.environ.get("MEMORY_R1_PLANNER_MODEL", "")
                or os.environ.get("MEMORY_R1_MANAGER_MODEL", "")
            )
            retrieval_config["planner_base_url"] = (
                planner_base_url
                or os.environ.get("MEMORY_R1_PLANNER_BASE_URL", "")
                or os.environ.get("MEMORY_R1_MANAGER_BASE_URL", "")
            )
            retrieval_config["planner_api_key"] = (
                planner_api_key
                or os.environ.get("MEMORY_R1_PLANNER_API_KEY", "")
                or os.environ.get("MEMORY_R1_MANAGER_API_KEY", "EMPTY")
            )
            retrieval_config.setdefault("planner_timeout", 120)
            retrieval_config.setdefault("planner_max_tokens", 700)
            retrieval_config.setdefault("planner_validation_retries", 1)
            retrieval_config.setdefault("planner_query_max_chars", 6000)
            retrieval_config.setdefault("metadata_weight", 0.15)
            # These weights are traced but intentionally inactive while
            # hybrid_gme is in its output-preserving shadow stage.
            retrieval_config.setdefault("hybrid_gme_weight", 0.65)
            retrieval_config.setdefault("hybrid_structured_weight", 0.25)
            retrieval_config.setdefault("hybrid_lexical_weight", 0.10)
            retrieval_config.setdefault("hybrid_trace_topk", 20)
    
    # Process character_profile and multi_session_dialogues
    rounding_config = None
    if rounding_retrieval:
        _base_topk = int((retrieval_config or {}).get("topk", 10)) if isinstance(retrieval_config, dict) else 10
        _k = int(rounding_topk) if rounding_topk else _base_topk
        rounding_config = {
            "topk_rounds": _k,
            "candidate_topk": int(rounding_candidate_topk) if rounding_candidate_topk else 3 * _k,
            "image_join": bool(rounding_image_join),
        }
        print(f"Rounding-retrieval ENABLED (answer-side): {rounding_config} (default record topk {_base_topk})")
    memory_agent = DialogueAgent(
        memory_name, DialogueAgentMemoryConfig, model_name=model_name, seed=seed,
        answer_backend=answer_backend, answer_config=answer_config,
        rounding_config=rounding_config,
    )

    retriever = getattr(memory_agent.memory, "multimodal_retrieval", None)
    actual_encoder = getattr(retriever, "encoder", None)
    actual_encoder_class = type(actual_encoder).__name__ if actual_encoder is not None else None
    if require_gme and actual_encoder_class != required_encoder_class:
        raise RuntimeError(
            f"This retrieval experiment requires an instantiated {required_encoder_class}; "
            f"found {actual_encoder_class or 'no encoder'}. Encoder fallback is not allowed."
        )
    checkpoint_load_report = getattr(actual_encoder, "checkpoint_load_report", None)
    if require_gme and not (
        isinstance(checkpoint_load_report, dict)
        and checkpoint_load_report.get("integrity_ok") is True
    ):
        raise RuntimeError(
            f"This retrieval experiment requires a fully loaded {required_encoder_class} checkpoint; "
            f"checkpoint report={json.dumps(checkpoint_load_report, ensure_ascii=False)}"
        )

    trace_context = {
        "trace_path": retrieval_trace_file,
        "strict": bool(require_gme or require_planner),
        "data_name": data_name,
        "memory_name": memory_name,
        "llm_name": llm_name,
        "seed": seed,
        "retrieval_mode": retrieval_mode,
        "manager_retrieval_mode": manager_retrieval_mode,
        "answer_retrieval_mode": answer_retrieval_mode,
        "retrieval_image_safety_cap": retrieval_image_safety_cap,
        "retrieval_image_single_cap": retrieval_image_single_cap,
        "retrieval_query_image_cap": retrieval_query_image_cap,
        "require_planner": bool(require_planner),
        "planner_model": getattr(getattr(retriever, "config", None), "planner_model", None),
        "rounding_retrieval": rounding_config or False,
    }
    store_op = getattr(memory_agent.memory, "store_op", None)
    recall_op = getattr(memory_agent.memory, "recall_op", None)
    if store_op is not None and hasattr(store_op, "retrieval_trace_context"):
        store_op.retrieval_trace_context = dict(trace_context)
    if recall_op is not None and hasattr(recall_op, "retrieval_trace_context"):
        recall_op.retrieval_trace_context = dict(trace_context)

    memory_agent.reset()

    # Get sample_id from character_profile
    character_profile = dataset.get("character_profile", {})
    sample_id = character_profile.get("name", data_name)
    
    conversation_data = dataset.get("multi_session_dialogues", [])  # Use .get() to avoid KeyError
    qa_pairs = dataset.get("human-annotated QAs", [])  # Use .get() to avoid KeyError
    selected_qa_pairs = [
        (qa_idx, qa)
        for qa_idx, qa in enumerate(qa_pairs)
        if qa_is_selected(
            data_name=data_name,
            qa_idx=qa_idx,
            qa=qa,
            split_index=split_index,
            include_points=include_points,
            exclude_points=exclude_points,
        )
    ]
    
    if max_qas is not None and max_qas > 0:
        selected_qa_pairs = selected_qa_pairs[:max_qas]
    
    if not selected_qa_pairs:
        print(f"No selected QA pairs for dataset {data_name}; continuing with empty result.")
    
    # Process conversation data
    processed_dialogs = process_conversation(conversation_data, data_dir=DATA_DIR, character_profile=character_profile)
    
    if not processed_dialogs:
        print(f"No valid conversation data in {sample_id}, skip")
        return

    # Dynamically set speaker_a based on character_profile
    if character_profile and character_profile.get("name"):
        speaker_a = f"user ({character_profile.get('name')})"
    else:
        speaker_a = "user"
    # Optional override for human-human dialogues (e.g. LoCoMo): the converter
    # sets character_profile["speaker_b_label"] such as "friend (Melanie)".
    speaker_b = (character_profile or {}).get("speaker_b_label") or "assistant"
    
    """
    We need to initialize the memory modules here with the historical data
    """
    memory_start = time.time()
    loaded_snapshot_meta = None
    if load_memory_snapshot:
        # Frozen-bank mode: restore the final bank and skip the manager entirely.
        loaded_snapshot_meta = load_memory_bank_snapshot(
            memory_agent, load_memory_snapshot, data_name=data_name, memory_name=memory_name,
        )
        print(
            f"Memory bank restored from {load_memory_snapshot}: "
            f"{loaded_snapshot_meta['record_count']} records, snapshot_id_match="
            f"{loaded_snapshot_meta['snapshot_id_match']} ({loaded_snapshot_meta['rebuild_seconds']:.1f}s)"
        )
    else:
        for dialog in tqdm(processed_dialogs, desc="Processing dialogs", total=len(processed_dialogs)):
            try:
                memory_agent.memory_store(dialog)
            except Exception as e:
                if require_gme or require_planner:
                    raise
                print(f"Warning: Failed to store dialog {dialog.get('dialogue_id', 'unknown')}: {e}. Skipping...")
                continue
        # Session-granularity managers (MemoryR1MMMemory, granularity=session) buffer a whole
        # session and only decide on session change; flush the final buffered session.
        try:
            store_op = getattr(memory_agent.memory, "store_op", None)
            if store_op is not None and hasattr(store_op, "flush"):
                store_op.flush()
        except Exception as e:
            if require_gme or require_planner:
                raise
            print(f"Warning: Failed to flush buffered session memory: {e}")
    memory_duration = time.time() - memory_start if processed_dialogs else 0.0

    if memory_snapshot_dir:
        records = memory_agent.memory.storage.get_all_memory_in_order()
        snapshot_path = os.path.join(
            memory_snapshot_dir,
            memory_name,
            f"{data_name}_memory_bank.json",
        )
        snapshot = write_memory_snapshot(
            snapshot_path,
            records,
            metadata={
                "data_name": data_name,
                "memory_name": memory_name,
                "llm_name": llm_name,
                "seed": seed,
                "retrieval_mode": retrieval_mode,
                "manager_retrieval_mode": manager_retrieval_mode,
                "answer_retrieval_mode": answer_retrieval_mode,
                "retrieval_image_safety_cap": retrieval_image_safety_cap,
                "retrieval_image_single_cap": retrieval_image_single_cap,
                "retrieval_query_image_cap": retrieval_query_image_cap,
                "require_planner": bool(require_planner),
                "planner_model": getattr(getattr(retriever, "config", None), "planner_model", None),
                "retriever_class": type(retriever).__name__ if retriever is not None else None,
                "encoder_class": actual_encoder_class,
                "encoder_checkpoint_load_report": checkpoint_load_report,
                "encoder_path": getattr(
                    getattr(getattr(retriever, "config", None), "encoder", None),
                    "path",
                    None,
                ),
                "retrieval_topk": getattr(getattr(retriever, "config", None), "topk", None),
                "manager_enabled": getattr(store_op, "enabled", None),
                "manager_mode": getattr(store_op, "mode", None),
                "manager_model": getattr(store_op, "manager_model", None),
                "manager_granularity": getattr(store_op, "granularity", None),
                "manager_related_topk": getattr(store_op, "related_topk", None),
                "manager_overview_pin_cap": getattr(store_op, "overview_pin_cap", None),
            },
        )
        print(
            f"Memory snapshot saved to {snapshot_path} "
            f"({snapshot['record_count']} records, {snapshot['snapshot_id']})"
        )

    # process QA pairs
    qa_count = len(selected_qa_pairs)
    qa_start = time.time()
    for qa_idx, qa in tqdm(selected_qa_pairs, desc="Processing QA pairs", total=qa_count):
        question = qa.get("question", "")
        question_image = None
        question_image_caption = None
        
        if qa.get("question_image"):
            question_image_path = qa.get("question_image", "")
            # Handle relative path "../image/DatasetName/file.jpg"
            if not os.path.isabs(question_image_path):
                if question_image_path.startswith("../image/"):
                    rel_path = question_image_path.replace("../image/", "")
                    question_image = os.path.join(IMAGE_DIR, rel_path)
                else:
                    question_image = os.path.join(IMAGE_DIR, question_image_path)
            else:
                question_image = question_image_path

            # Get caption for question_image (field name is image_caption)
            question_image_caption = qa.get("image_caption", None)
        
        original_answer = qa.get("answer", "")
        category = qa.get("point", "")  # Data format uses "point" instead of "category"
        
        # Load format constraint based on category (case insensitive)
        format_constraint = None
        if category:
            category_upper = category.upper()
            if category_upper == "AR":
                format_constraint = load_prompt_file("ar_prompt.txt")
            elif category_upper == "CD":
                format_constraint = load_prompt_file("cd_prompt.txt")
            elif category_upper == "VS":
                format_constraint = load_prompt_file("vs_prompt.txt")
        
        # Handle case where session_id might be a list
        qa_session_id = qa.get("session_id", "")
        if isinstance(qa_session_id, list) and len(qa_session_id) > 0:
            qa_session_id = qa_session_id[0]
        
        if not question:
            continue

        # Ground-truth provenance is trace metadata only. It is never included
        # in the retrieval query, memory context, or answer prompt.
        clue_ids = qa.get("clue", [])
        if not isinstance(clue_ids, list):
            clue_ids = []
        if recall_op is not None and hasattr(recall_op, "retrieval_trace_context"):
            recall_op.retrieval_trace_context = {
                **trace_context,
                "qa_index": qa_idx,
                "qa_session_id": qa_session_id,
                "category": category,
                "clue": clue_ids,
                "gold_answer": original_answer,
            }

        # Retrieve related memory - pass path and caption (if exists)
        try:
            observation_image = None
            if question_image:
                observation_image = {'path': question_image}
                if question_image_caption:
                    observation_image['caption'] = question_image_caption
            
            memory_context = memory_agent.memory_recall(
                question, 
                observation_image
            )
            # Ensure memory_context is not None
            if memory_context is None:
                memory_context = []
                print(f"Warning: Memory context is None for question: {question[:50]}...")
        except Exception as e:
            if require_gme or require_planner:
                raise
            print(f"Error retrieving memory for question: {question[:50]}... Error: {e}")
            memory_context = []  # Set default value
                
        # Save retrieval information for later evaluation (if enabled)
        retrieved_ids = []
        if eval_retrieval_metrics:
            try:
                retrieved_ids = getattr(memory_agent.memory.recall_op, 'last_retrieved_ids', []) or []
            except AttributeError:
                # recall_op may not exist or may not have last_retrieved_ids attribute
                retrieved_ids = []
            except Exception as e:
                print(f"Warning: Failed to get retrieved_ids: {e}")
                retrieved_ids = []
            
            # Normalize to strings
            try:
                retrieved_ids = [str(x) for x in retrieved_ids]
                # Deduplicate preserving order
                seen = set()
                retrieved_ids = [x for x in retrieved_ids if not (x in seen or seen.add(x))]
            except Exception as e:
                print(f"Warning: Failed to normalize retrieved_ids: {e}")
                retrieved_ids = []
        
        # Generate the system response with the retrieved memory
        try:
            # Build observation_image for response (containing path and caption)
            response_observation_image = None
            if question_image:
                response_observation_image = {'path': question_image}
                if question_image_caption:
                    response_observation_image['caption'] = question_image_caption
            
            if hasattr(memory_agent.vlm, "last_call_info"):
                memory_agent.vlm.last_call_info = {}
            system_answer = memory_agent.response(
                memory_context, 
                question, 
                speaker_a, 
                speaker_b, 
                response_observation_image,
                format_constraint=format_constraint  # Pass format constraint
            )
            # Ensure system_answer is not None
            if system_answer is None:
                system_answer = ""
                print(f"Warning: System answer is None for question: {question[:50]}...")
        except Exception as e:
            print(f"Error generating response for question: {question[:50]}... Error: {e}")
            system_answer = ""  # Set default value to avoid program crash

        # Save result for the current QA pair
        result_item = {
            "sample_id": sample_id,
            "data_name": data_name,
            "qa_index": qa_idx,
            "session_id": qa_session_id,
            "speaker_a": speaker_a,
            "speaker_b": speaker_b,
            "question": question,
            "system_answer": system_answer,
            "original_answer": original_answer,
            "category": category,
            "timestamp": get_timestamp(),
        }
        if answer_backend != "local":
            result_item["answer_backend"] = answer_backend
            result_item["answer_model"] = getattr(memory_agent.vlm, "model_name", model_name)
            for key, value in (getattr(memory_agent.vlm, "last_call_info", None) or {}).items():
                result_item[f"answer_{key}"] = value
        if rounding_config:
            for key, value in (memory_agent.last_rounding_stats or {}).items():
                result_item[f"rounding_{key}"] = value
        
        # Add retrieval information if enabled
        if eval_retrieval_metrics:
            result_item["retrieved_ids"] = retrieved_ids
            result_item["clue"] = clue_ids
        
        results.append(result_item)
    qa_duration = time.time() - qa_start if qa_pairs else 0.0
        
    # Final saving
    if save_results:
        try:
            with open(output_file, "w", encoding="utf-8") as f:
                json.dump(results, f, ensure_ascii=False, indent=2)
            print(f"Results saved to {output_file}")
        except Exception as e:
            print(f"Error saving result: {e}")

    if save_results and (answer_backend != "local" or load_memory_snapshot):
        run_info = {
            "data_name": data_name,
            "llm_name": llm_name,
            "memory_name": memory_name,
            "answer_backend": answer_backend,
            "answer_model": getattr(memory_agent.vlm, "model_name", model_name),
            "answer_config": {k: v for k, v in (answer_config or {}).items()},
            "answer_call_stats": getattr(memory_agent.vlm, "call_stats", None),
            "loaded_snapshot": loaded_snapshot_meta,
            "retrieval_mode": retrieval_mode,
            "answer_retrieval_mode": answer_retrieval_mode,
            "encoder_class": actual_encoder_class,
            "retrieval_topk": getattr(getattr(retriever, "config", None), "topk", None),
            "qa_count": qa_count,
            "qa_time_seconds": qa_duration,
            "recorded_at": get_timestamp(),
        }
        run_info_file = os.path.join(os.path.dirname(output_file), f"{data_name_underscore}_answer_run.json")
        try:
            with open(run_info_file, "w", encoding="utf-8") as f:
                json.dump(run_info, f, ensure_ascii=False, indent=2, default=str)
            print(f"Answer-run info saved to {run_info_file}")
        except Exception as e:
            print(f"Error saving answer-run info: {e}")

    if save_efficiency:
        efficiency_metrics = {
            "sample_id": sample_id,
            "llm_name": llm_name,
            "memory_name": memory_name,
            "is_multimodal": is_multimodal,
            "conversation_turns": len(processed_dialogs),
            "qa_count": qa_count,
            "memory_time_seconds": memory_duration,
            "qa_time_seconds": qa_duration,
            "total_time_seconds": memory_duration + qa_duration,
            "recorded_at": get_timestamp(),
        }
        efficiency_file = os.path.join(
            os.path.dirname(output_file),
            f"{data_name_underscore}_efficiency.json",
        )
        try:
            with open(efficiency_file, "w", encoding="utf-8") as f:
                json.dump(efficiency_metrics, f, ensure_ascii=False, indent=2)
            print(f"Efficiency metrics saved to {efficiency_file}")
        except Exception as e:
            print(f"Error saving efficiency metrics: {e}")


if __name__ == '__main__':
    ############################ get-args ####################################
    parser = argparse.ArgumentParser()
    parser.add_argument('--llm_name', default='qwen2-5-vl-7b',
                        help="Answerer tag. With --answer_backend local one of: qwen2-5-7b, qwen2-5-vl-3b, "
                             "qwen2-5-vl-7b, qwen2-5-vl-32b, gpt-4o-mini, gemini-2.5-flash, gemini-2.5-flash-lite. "
                             "With --answer_backend ollama any tag (used only to name the results directory).")
    parser.add_argument(
        "--memory_name",
        default="MMMemory",
        choices=[
            "FUMemory",
            "STMemory",
            "LTMemory",
            "GAMemory",
            "MGMemory",
            "RFMemory",
            "MMMemory",
            "MemoryR1MMMemory",
            "MMFUMemory",
            "NGMemory",
            "AUGUSTUSMemory",
            "UniversalRAGMemory",
        ],
    )
    parser.add_argument('--data_name', default=None, help='Conversation name (e.g., Dog_Behavior_Research_Academic_Life). If not specified, every conversation of --split_file is processed, or every conversation of the dialog directory with --all_datasets.')
    parser.add_argument('--all_datasets', action="store_true", help='Process all available conversations in the dialog directory')
    parser.add_argument('--save_results', action="store_true", help='Save QA performance results JSON')
    parser.add_argument('--save_efficiency', action="store_true", help='Save efficiency metrics JSON')
    parser.add_argument('--eval_retrieval_metrics', action="store_true", help='Evaluate retrieval metrics (mAP@K, Recall@K, HitRate@K, Precision@K)')
    parser.add_argument('--eval_topk', type=int, default=10, help='Top-K cutoff for retrieval metrics')
    parser.add_argument('--seed', type=int, default=42, help='Global random seed')
    parser.add_argument(
        "--split_file",
        default=None,
        help="Optional JSONL/JSON split file. Rows should include data_name or dialog_file, plus qa_index/question/id.",
    )

    parser.add_argument(
        "--include_points",
        default=None,
        help="Comma-separated task categories to include, e.g. VS,TTL,KR.",
    )

    parser.add_argument(
        "--exclude_points",
        default=None,
        help="Comma-separated task categories to exclude, e.g. FR,TR,VR,MR,CD,AR.",
    )

    parser.add_argument(
        "--max_qas",
        type=int,
        default=None,
        help="Optional maximum number of selected QAs per dataset, useful for debugging.",
    )

    parser.add_argument(
        "--result_dir",
        default=None,
        help="Optional override for RESULT_DIR.",
    )
    parser.add_argument(
        "--retrieval_trace_file",
        default=None,
        help="Optional JSONL path for behavior-preserving manager/read retrieval traces.",
    )
    parser.add_argument(
        "--memory_snapshot_dir",
        default=None,
        help="Optional root directory for frozen final-bank JSON snapshots.",
    )
    parser.add_argument(
        "--require_gme",
        action="store_true",
        help="Fail the run unless the instantiated multimodal retriever uses GMEEncoder.",
    )
    parser.add_argument(
        "--require_encoder",
        default=None,
        help="Fail the run unless the retriever's encoder class is exactly this name and its "
             "checkpoint loaded with integrity (e.g. GMEEncoder, Qwen3VLEmbeddingEncoder). "
             "Implies the strictness of --require_gme.",
    )
    parser.add_argument(
        "--retrieval_mode",
        choices=["original_gme", "planner_gme", "hybrid_gme"],
        default="original_gme",
        help="Retrieval mode for both manager-write and answer-read unless overridden.",
    )
    parser.add_argument(
        "--manager_retrieval_mode",
        choices=["original_gme", "planner_gme", "hybrid_gme"],
        default=None,
        help="Optional manager-write override for retrieval ablations.",
    )
    parser.add_argument(
        "--answer_retrieval_mode",
        choices=["original_gme", "planner_gme", "hybrid_gme"],
        default=None,
        help="Optional answer-read override for retrieval ablations.",
    )
    parser.add_argument(
        "--retrieval_image_safety_cap",
        type=int,
        default=5,
        help="Hard maximum delivered old-bank images for planner retrieval.",
    )
    parser.add_argument(
        "--retrieval_image_single_cap",
        type=int,
        default=3,
        help="Maximum images considered for singularly worded image requests.",
    )
    parser.add_argument(
        "--retrieval_query_image_cap",
        type=int,
        default=3,
        help="Maximum old-bank images when the query itself contains an image.",
    )
    parser.add_argument(
        "--require_planner",
        action="store_true",
        help=(
            "Fail planner_gme/hybrid_gme runs instead of using the "
            "deterministic fallback plan."
        ),
    )
    parser.add_argument(
        "--planner_model",
        default=None,
        help="Planner model ID; defaults to MEMORY_R1_PLANNER_MODEL, then the manager model.",
    )
    parser.add_argument(
        "--planner_base_url",
        default=None,
        help="OpenAI-compatible planner URL; defaults to planner/manager environment settings.",
    )
    parser.add_argument(
        "--planner_api_key",
        default=None,
        help="Planner API key; defaults to planner/manager environment settings.",
    )
    parser.add_argument(
        "--load_memory_snapshot",
        default=None,
        help="Frozen final-bank JSON (from --memory_snapshot_dir) to restore instead of re-running the manager.",
    )
    parser.add_argument("--answer_backend", choices=["local", "ollama"], default="local",
                        help="local = in-process Qwen2-VL (default); ollama = native /api/chat of a local Ollama server.")
    parser.add_argument("--answer_model", default=None, help="Ollama model tag, e.g. qwen3.5:9b.")
    parser.add_argument("--answer_base_url", default="http://127.0.0.1:11434", help="Ollama server URL.")
    parser.add_argument("--answer_think", choices=["off", "on"], default="off", help="Ollama thinking mode.")
    parser.add_argument("--answer_max_tokens", type=int, default=None,
                        help="num_predict (default 256 for think=off, 4096 for think=on).")
    parser.add_argument("--answer_num_ctx", type=int, default=32768, help="Ollama num_ctx.")
    parser.add_argument("--answer_image_max_pixels", type=int, default=1280 * 28 * 28,
                        help="Client-side image cap (pixels); 0 disables. Default = local Qwen2-VL max_pixels.")
    parser.add_argument("--answer_timeout", type=float, default=600.0, help="Per-request timeout (s).")
    parser.add_argument("--answer_temperature", type=float, default=0.0)
    parser.add_argument("--answer_debug_dump", default=None,
                        help="Write the first (image-redacted) Ollama request here for prompt inspection.")
    parser.add_argument("--rounding_retrieval", action="store_true",
                        help="Opt-in answer-side mode: group retrieved records by source round, rank rounds, merge "
                             "member texts, and join the round's image from the bank (see run/rounding_retrieval.py). "
                             "Off = unchanged default recall.")
    parser.add_argument("--rounding_topk", type=int, default=None, help="Rounds to keep (default = retrieval topk).")
    parser.add_argument("--rounding_candidate_topk", type=int, default=None,
                        help="Record candidates fetched before grouping (default = 3 x rounding_topk).")
    parser.add_argument("--rounding_no_image_join", action="store_true",
                        help="Ablation: group rounds but do not join images from the bank index.")
    args = parser.parse_args()

    seed_everything(args.seed)
    
    if args.result_dir:
        RESULT_DIR = args.result_dir

    split_index = load_split_index(args.split_file) if args.split_file else None
    include_points = parse_csv_set(args.include_points)
    exclude_points = parse_csv_set(args.exclude_points)

    if split_index is not None:
        print(f"Loaded split file: {args.split_file}")
        print(f"Split datasets: {len(split_index)}")

    if include_points:
        print(f"Including QA points: {sorted(include_points)}")

    if exclude_points:
        print(f"Excluding QA points: {sorted(exclude_points)}")

    answer_config = None
    if args.answer_backend == 'ollama':
        if not args.answer_model:
            raise ValueError("--answer_backend ollama requires --answer_model")
        OPENAI_APIKEY = 'ollama'
        OPENAI_APIBASE = args.answer_base_url
        OPENAI_MODEL = args.answer_model
        answer_config = {
            "model": args.answer_model,
            "base_url": args.answer_base_url,
            "think": args.answer_think == "on",
            "max_tokens": args.answer_max_tokens or (4096 if args.answer_think == "on" else 256),
            "fallback_max_tokens": 256,
            "num_ctx": args.answer_num_ctx,
            "image_max_pixels": args.answer_image_max_pixels,
            "timeout": args.answer_timeout,
            "temperature": args.answer_temperature,
            "debug_dump_path": args.answer_debug_dump,
        }
    elif args.llm_name == 'qwen2-5-7b' or args.llm_name == 'qwen2-5-vl-3b' or args.llm_name == 'qwen2-5-vl-7b' or args.llm_name == 'qwen2-5-vl-32b': # flexible to be extended
        # local VLLM API
        OPENAI_APIKEY = 'EMPTY' # [Replace with your API key]
        OPENAI_APIBASE = 'http://localhost:8000/v1' # [Replace with your API base url]
        OPENAI_MODEL = 'Qwen/Qwen2-VL-7B-Instruct' # [Replace with your model path, e.g., xxx/{args.llm_name}]
    elif args.llm_name == 'gpt-4o-mini':
        # Openrouter API
        OPENAI_APIKEY = '' # [Replace with your API key]
        OPENAI_APIBASE = 'https://openrouter.ai/api/v1' # [Replace with your API base url]
        OPENAI_MODEL = 'openai/gpt-4o-mini' # [Replace with your model name, e.g., openai/gpt-4o-mini]
    elif args.llm_name == 'gemini-2.5-flash' or args.llm_name == 'gemini-2.5-flash-lite':
        # Google Gemini API
        OPENAI_APIKEY = '' # [Replace with your API key]
        OPENAI_APIBASE = 'https://generativelanguage.googleapis.com/v1beta/openai/' # [Replace with your API base url]
        OPENAI_MODEL = args.llm_name # [Replace with your model name, e.g., gemini-2.5-flash]   
    else:
        raise ValueError(f"Unsupported LLM name: {args.llm_name}")

    if args.memory_name == 'FUMemory':
        DialogueAgentMemoryConfig = DEFAULT_FUMEMORY
    elif args.memory_name == 'STMemory':
        DialogueAgentMemoryConfig = DEFAULT_STMEMORY
    elif args.memory_name == 'LTMemory':
        DialogueAgentMemoryConfig = DEFAULT_LTMEMORY
    elif args.memory_name == 'GAMemory':
        DialogueAgentMemoryConfig = DEFAULT_GAMEMORY
    elif args.memory_name == 'MGMemory':
        DialogueAgentMemoryConfig = DEFAULT_MGMEMORY
    elif args.memory_name == 'RFMemory':
        DialogueAgentMemoryConfig = DEFAULT_RFMEMORY
    elif args.memory_name == 'MMMemory':  
        DialogueAgentMemoryConfig = DEFAULT_MMMEMORY
        
        try:
            encoder_cfg = DialogueAgentMemoryConfig['multimodal_retrieval']['encoder']
            if encoder_cfg.get('path', '') in ['', 'Alibaba-NLP/gte-multimodal-base']:
                encoder_cfg['path'] = 'Alibaba-NLP/gme-Qwen2-VL-2B-Instruct'
                encoder_cfg['name'] = 'gme-qwen2-vl-2b'
                encoder_cfg['dimension'] = 1536
                print("\n[INFO] Patched multimodal encoder path with Alibaba-NLP/gme-Qwen2-VL-2B-Instruct\n")
        except KeyError:
            pass
        try:
            truncation_cfg = DialogueAgentMemoryConfig['recall']['truncation']
            if truncation_cfg.get('path', '') == '':
                truncation_cfg['path'] = OPENAI_MODEL
                print(f"\n[INFO] Patched multimodal truncation tokenizer path with {OPENAI_MODEL}\n")
        except KeyError:
            pass
    
    elif args.memory_name == "MemoryR1MMMemory":
        DialogueAgentMemoryConfig = DEFAULT_MEMORYR1_MMMEMORY
    
    elif args.memory_name == 'MMFUMemory':  
        import copy
        DialogueAgentMemoryConfig = copy.deepcopy(DEFAULT_MMFUMEMORY)
        if DialogueAgentMemoryConfig['recall']['truncation'].get('path', '') == '':
            DialogueAgentMemoryConfig['recall']['truncation']['path'] = OPENAI_MODEL
            print(f"\n[INFO] Patched MMFUMemory truncation tokenizer path with {OPENAI_MODEL}\n")
        # Adjust tokens_per_image based on model type
        if args.llm_name in ['qwen2-5-7b', 'qwen2-5-vl-3b', 'qwen2-5-vl-7b', 'qwen2-5-vl-32b']:
            # Qwen series: 256 tokens per image
            DialogueAgentMemoryConfig['recall']['truncation']['tokens_per_image'] = 256
        elif args.llm_name in ['gpt-4o-mini', 'gemini-2.5-flash', 'gemini-2.5-flash-lite']:
            # GPT/Gemini series: 576 tokens per image
            DialogueAgentMemoryConfig['recall']['truncation']['tokens_per_image'] = 576
        print(f"MMFUMemory configured with tokens_per_image={DialogueAgentMemoryConfig['recall']['truncation']['tokens_per_image']} for model {args.llm_name}")
    elif args.memory_name == 'NGMemory':  
        DialogueAgentMemoryConfig = DEFAULT_NGMEMORY
    elif args.memory_name == 'AUGUSTUSMemory':  
        import copy
        DialogueAgentMemoryConfig = copy.deepcopy(DEFAULT_AUGUSTUSMEMORY)
        try:
            truncation_cfg = DialogueAgentMemoryConfig['recall']['truncation']
            if truncation_cfg.get('path', '') == '':
                truncation_cfg['path'] = OPENAI_MODEL
                print(f"\n[INFO] Patched AUGUSTUS truncation tokenizer path with {OPENAI_MODEL}\n")
        except KeyError:
            pass
        try:
            concept_llm_cfg = DialogueAgentMemoryConfig['concept_extractor']['llm']
            if concept_llm_cfg.get('name', '') == '':
                concept_llm_cfg['name'] = OPENAI_MODEL
                print(f"\n[INFO] Patched AUGUSTUS concept extractor model with {OPENAI_MODEL}\n")
        except KeyError:
            pass
    elif args.memory_name == 'UniversalRAGMemory':  
        DialogueAgentMemoryConfig = DEFAULT_UNIVERSALRAGMEMORY
        try:
            encoder_cfg = DialogueAgentMemoryConfig['storage']['encoder']
            if encoder_cfg.get('path', '') in ['', 'Alibaba-NLP/gte-multimodal-base']:
                encoder_cfg['path'] = 'Alibaba-NLP/gme-Qwen2-VL-2B-Instruct'
                encoder_cfg['name'] = 'gme-qwen2-vl-2b'
                encoder_cfg['dimension'] = 1536
                print("\n[INFO] Patched UniversalRAG encoder path with Alibaba-NLP/gme-Qwen2-VL-2B-Instruct\n")
        except KeyError:
            pass
        try:
            truncation_cfg = DialogueAgentMemoryConfig['recall']['truncation']
            if truncation_cfg.get('path', '') == '':
                truncation_cfg['path'] = OPENAI_MODEL
                print(f"\n[INFO] Patched UniversalRAG truncation tokenizer path with {OPENAI_MODEL}\n")
        except KeyError:
            pass
        print("Using UniversalRAGMemory with dynamic routing (no, document, image)")
    else:
        raise ValueError(f"Unsupported memory name: {args.memory_name}")

    # Determine which datasets to process.
    # If --split_file is provided, use the datasets appearing in that split.
    if split_index is not None:
        if args.data_name is not None:
            datasets = [args.data_name]
        else:
            datasets = sorted(split_index.keys())

        if not datasets:
            print("No datasets found in split file!")
            sys.exit(1)

        print(f"Processing {len(datasets)} datasets from split file.")
        print(f"Datasets: {', '.join(datasets)}")

    elif args.all_datasets:
        datasets = get_available_datasets()
        if not datasets:
            print("No datasets found in dialog directory!")
            sys.exit(1)
        print(f"Found {len(datasets)} datasets. Processing all datasets...")
        print(f"Datasets: {', '.join(datasets)}")

    else:
        if args.data_name is None:
            print("Error: Either --data_name, --all_datasets, or --split_file must be specified")
            sys.exit(1)
        datasets = [args.data_name]
    
    # Process each dataset
    for data_name in datasets:
        print(f"\n{'='*80}")
        print(f"Processing dataset: {data_name}")
        print(f"{'='*80}")
        try:
            run_mm_bench(
                args.llm_name,
                args.memory_name,
                DialogueAgentMemoryConfig,
                data_name,
                args.save_results,
                args.save_efficiency,
                args.eval_retrieval_metrics,
                args.eval_topk,
                model_name=OPENAI_MODEL,
                seed=args.seed,
                split_index=split_index,
                include_points=include_points,
                exclude_points=exclude_points,
                max_qas=args.max_qas,
                retrieval_trace_file=args.retrieval_trace_file,
                memory_snapshot_dir=args.memory_snapshot_dir,
                require_gme=bool(args.require_gme or args.require_encoder),
                required_encoder_class=(args.require_encoder or "GMEEncoder"),
                retrieval_mode=args.retrieval_mode,
                manager_retrieval_mode=args.manager_retrieval_mode,
                answer_retrieval_mode=args.answer_retrieval_mode,
                retrieval_image_safety_cap=args.retrieval_image_safety_cap,
                retrieval_image_single_cap=args.retrieval_image_single_cap,
                retrieval_query_image_cap=args.retrieval_query_image_cap,
                require_planner=args.require_planner,
                planner_model=args.planner_model,
                planner_base_url=args.planner_base_url,
                planner_api_key=args.planner_api_key,
                load_memory_snapshot=args.load_memory_snapshot,
                answer_backend=args.answer_backend,
                answer_config=answer_config,
                rounding_retrieval=args.rounding_retrieval,
                rounding_topk=args.rounding_topk,
                rounding_candidate_topk=args.rounding_candidate_topk,
                rounding_image_join=not args.rounding_no_image_join,
            )
        except Exception as e:
            print(f"Error processing dataset {data_name}: {e}")
            import traceback
            traceback.print_exc()
            if args.require_gme or args.require_planner:
                raise
            continue
    
    if args.all_datasets:
        print(f"\n{'='*80}")
        print(f"Completed processing {len(datasets)} datasets")
        print(f"{'='*80}")
