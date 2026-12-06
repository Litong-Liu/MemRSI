from __future__ import annotations

from run_bench import VLLMOpenAIAnswerAgent


def test_remote_reward_payload_and_strict_extraction_match_frozen_contract() -> None:
    agent = object.__new__(VLLMOpenAIAnswerAgent)
    agent.model_name = "/models/Qwen3.5-9B"
    agent.stop_sequences = ["<|im_end|>"]
    agent.debug_dump_path = None
    agent._debug_dumped = False
    agent.last_call_info = {}
    agent.call_stats = {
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
    observed = {}

    def fake_post(payload):
        observed.update(payload)
        return {
            "choices": [
                {
                    "message": {"content": "final answer<|im_end|>synthetic user"},
                    "finish_reason": "stop",
                }
            ],
            "usage": {"prompt_tokens": 111, "completion_tokens": 4},
        }

    agent._post_chat = fake_post
    messages = [
        {"role": "system", "content": "frozen"},
        {"role": "user", "content": "question"},
    ]
    result = agent.run(messages)

    assert result == {"result": "final answer"}
    assert observed == {
        "model": "/models/Qwen3.5-9B",
        "messages": messages,
        "n": 1,
        "temperature": 0.0,
        "top_p": 1.0,
        "max_tokens": 256,
        "seed": 42,
        "chat_template_kwargs": {
            "enable_thinking": False,
            "reasoning_effort": "medium",
        },
        "stop": ["<|im_end|>"],
    }
    assert agent.last_call_info["control_token_truncated"] is True
    assert agent.call_stats["control_token_outputs"] == 1


def test_unclosed_thinking_fails_closed() -> None:
    cleaned, info = VLLMOpenAIAnswerAgent._clean_strict_single_turn(
        "copied question <think>unfinished"
    )
    assert cleaned == ""
    assert info["unclosed_thinking"] is True
