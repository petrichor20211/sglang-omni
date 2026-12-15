# SPDX-License-Identifier: Apache-2.0
"""Session prompt construction and chat template tokenization."""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Literal, Protocol

from sglang_omni.models.amphionlive.frontend_contract import (
    FrontendContract,
    SessionToolSelection,
    parse_session_tools,
)
from sglang_omni.models.amphionlive.json_fields import JsonObject
from sglang_omni.models.amphionlive.prompt_profiles import (
    CHECKPOINT_PROMPT_PROFILES,
    CHINESE_PROMPTS_FILENAME,
    DEFAULT_CHINESE_SYSTEM_PROMPTS,
    DEFAULT_V5_1_DELEGATION_PROMPTS,
    DELEGATION_PROMPTS_V5_1_FILENAME,
    SUPPORTED_PROMPT_LANGUAGES,
    V5_1_CONTRACT_SHA256,
    PromptLanguage,
    PromptProfile,
    format_frontend_system_text,
    load_optional_string_mapping,
)
from sglang_omni.models.amphionlive.spec import AmphionLiveSpec

MAX_ASSISTANT_INSTRUCTIONS_CHARS = 4000
MAX_SESSION_INSTRUCTIONS_CHARS = 12000

SessionMode = Literal["qa", "delegation"]
SUPPORTED_SESSION_MODES: tuple[SessionMode, ...] = ("qa", "delegation")


class TokenEncoding(Protocol):
    input_ids: list[int]


class ChatTemplateTokenizer(Protocol):
    def apply_chat_template(
        self,
        conversation: list[dict[str, str]],
        *,
        tools: list[JsonObject] | None = None,
        tokenize: bool = False,
        enable_thinking: bool = False,
    ) -> str: ...

    def __call__(
        self, text: str, *, add_special_tokens: bool = False
    ) -> TokenEncoding: ...

    def convert_tokens_to_ids(self, token: str) -> int: ...


@dataclass(frozen=True, kw_only=True)
class SessionPromptContext:
    """Resolved per-session system text, tool selection, and normalized memories."""

    system_text: str
    tool_selection: SessionToolSelection
    memories: tuple[str, ...]


class SessionPromptLayout:
    """Chat-template prompt builder shared across Qwen3.5 9B and Qwen3 4B/1.7B."""

    def __init__(
        self,
        tokenizer: ChatTemplateTokenizer,
        contract: FrontendContract,
        *,
        assistant_instructions: str = "",
        qa_assistant_prompt: bool = False,
        memory_tool: bool | None = None,
        prompt_profile: PromptProfile = "9b_reproduction",
        chinese_system_prompts: Mapping[str, str] | None = None,
        delegation_prompts_v5_1: Mapping[PromptLanguage, str] | None = None,
    ) -> None:
        if len(assistant_instructions) > MAX_ASSISTANT_INSTRUCTIONS_CHARS:
            raise ValueError(
                f"assistant_instructions must be at most {MAX_ASSISTANT_INSTRUCTIONS_CHARS} characters"
            )
        else:
            pass
        self.tokenizer: ChatTemplateTokenizer = tokenizer
        self.contract: FrontendContract = contract
        self.assistant_instructions: str = assistant_instructions.strip()
        self.qa_assistant_prompt: bool = bool(qa_assistant_prompt)
        self.prompt_profile: PromptProfile = prompt_profile
        training = prompt_profile == "training"
        self.suppress_memory_calls: bool = training and not memory_tool
        self.display_only_memory: bool = training and memory_tool is None
        self.frontend_tools: list[JsonObject] = [
            tool
            for tool in contract.frontend_tools(for_context=not training)
            if memory_tool
            or self.display_only_memory
            or (
                isinstance(tool["function"], dict)
                and tool["function"].get("name") != "memory"
            )
        ]
        self.delegate_mode: str | None = (
            "steer"
            if not training and contract.delegate_tool_override is not None
            else None
        )
        self.chinese_system_prompts: dict[str, str] = {
            **DEFAULT_CHINESE_SYSTEM_PROMPTS,
            **(dict(chinese_system_prompts) if chinese_system_prompts else {}),
        }
        self.delegation_prompts_v5_1: dict[PromptLanguage, str] = {
            **DEFAULT_V5_1_DELEGATION_PROMPTS,
            **(dict(delegation_prompts_v5_1) if delegation_prompts_v5_1 else {}),
        }

        rendered_probe = tokenizer.apply_chat_template(
            [
                {"role": "user", "content": "U"},
                {"role": "assistant", "content": "A"},
            ],
            tokenize=False,
            enable_thinking=False,
        )
        assistant_section = rendered_probe.split("<|im_end|>", 1)[1]
        reply_header, reply_tail = assistant_section.split("A", 1)
        if not reply_header.startswith(
            "<|im_start|>assistant"
        ) or not reply_tail.startswith("<|im_end|>"):
            raise ValueError(f"Unexpected chat template layout: {rendered_probe!r}")
        else:
            pass
        self.header_ids: list[int] = self.encode_text(reply_header)
        self.im_end_token_id: int = int(tokenizer.convert_tokens_to_ids("<|im_end|>"))

    @classmethod
    def from_spec(
        cls,
        tokenizer: ChatTemplateTokenizer,
        spec: AmphionLiveSpec,
        *,
        assistant_instructions: str = "",
        qa_assistant_prompt: bool = False,
        memory_tool: bool | None = None,
    ) -> SessionPromptLayout:
        contract = FrontendContract.from_file(
            spec.frontend_contract_path,
            expected_sha256=spec.frontend_contract_sha256,
        )
        backbone_config_path = spec.model_dir / "config.json"
        if contract.sha256 == V5_1_CONTRACT_SHA256 and backbone_config_path.is_file():
            backbone_config = json.loads(
                backbone_config_path.read_text(encoding="utf-8")
            )
            checkpoint = (
                backbone_config.get("model_type"),
                backbone_config.get("vocab_size"),
                backbone_config.get("hidden_size"),
                backbone_config.get("num_hidden_layers"),
                backbone_config.get("intermediate_size"),
            )
            prompt_profile = CHECKPOINT_PROMPT_PROFILES.get(
                checkpoint, "9b_reproduction"
            )
        else:
            prompt_profile = "9b_reproduction"
        chinese_prompts = load_optional_string_mapping(
            spec.model_dir / CHINESE_PROMPTS_FILENAME
        )
        raw_delegation = load_optional_string_mapping(
            spec.model_dir / DELEGATION_PROMPTS_V5_1_FILENAME
        )
        delegation_overrides: dict[PromptLanguage, str] = {}
        if "en" in raw_delegation:
            delegation_overrides["en"] = raw_delegation["en"]
        else:
            pass
        if "zh" in raw_delegation:
            delegation_overrides["zh"] = raw_delegation["zh"]
        else:
            pass
        return cls(
            tokenizer=tokenizer,
            contract=contract,
            assistant_instructions=assistant_instructions,
            qa_assistant_prompt=qa_assistant_prompt,
            memory_tool=memory_tool,
            prompt_profile=prompt_profile,
            chinese_system_prompts=chinese_prompts,
            delegation_prompts_v5_1=delegation_overrides,
        )

    def encode_text(self, text: str) -> list[int]:
        return list(self.tokenizer(text, add_special_tokens=False).input_ids)

    def system_text(
        self,
        mode: SessionMode,
        memories: Sequence[str] = (),
        *,
        language: PromptLanguage = "en",
        account_instructions: str = "",
        instructions: str = "",
        base_prompt: bool = True,
        without_delegate: bool = False,
    ) -> str:
        """Render the system prompt for a session mode, language, and operator instructions."""
        if instructions and not base_prompt:
            return instructions
        elif instructions and mode == "delegation" and not without_delegate:
            return f"{self.contract.system_prompt}\n\n{instructions}"
        else:
            pass

        if language not in SUPPORTED_PROMPT_LANGUAGES:
            raise ValueError(
                f"prompt_language must be one of {SUPPORTED_PROMPT_LANGUAGES}"
            )
        else:
            pass

        use_qa_prompt = mode == "qa" and (
            bool(instructions) or not self.qa_assistant_prompt
        )
        if use_qa_prompt:
            base_text = self.contract.qa_system_prompt
        elif mode == "delegation" and without_delegate:
            base_text = (
                self.contract.qa_unified_system_prompt or self.contract.qa_system_prompt
            )
        elif (
            mode == "delegation"
            and self.prompt_profile == "9b_reproduction"
            and self.contract.protocol == "duplex_v5_1"
        ):
            base_text = self.delegation_prompts_v5_1[language]
        else:
            base_text = self.contract.system_prompt

        if self.prompt_profile == "training" and language == "zh":
            base_text = self.chinese_system_prompts.get(base_text, base_text)
        else:
            pass
        if instructions:
            return f"{base_text}\n\n{instructions}" if base_text else instructions
        elif not use_qa_prompt and not self.suppress_memory_calls:
            base_text = format_frontend_system_text(base_text, memories)
        else:
            pass

        guideline_parts = [
            part for part in (self.assistant_instructions, account_instructions) if part
        ]
        if guideline_parts:
            guidelines = "\n\n".join(guideline_parts)
            return f"{base_text}\n\nConversation guidelines:\n{guidelines}"
        else:
            return base_text

    def tool_block(
        self,
        tools: bool | SessionToolSelection = True,
    ) -> list[JsonObject] | None:
        """Build the tool schema list passed to apply_chat_template."""
        if isinstance(tools, SessionToolSelection):
            contract_tools = [
                tool
                for tool in self.frontend_tools
                if isinstance(tool["function"], dict)
                and tool["function"].get("name") not in tools.without
            ]
            session_entries = [tool.to_chat_tool() for tool in tools.tools]
            return contract_tools + session_entries
        elif tools:
            return list(self.frontend_tools)
        elif self.qa_assistant_prompt:
            memory_only = [
                tool
                for tool in self.frontend_tools
                if isinstance(tool["function"], dict)
                and tool["function"].get("name") == "memory"
            ]
            return memory_only if memory_only else None
        else:
            return None

    def system_token_ids(
        self,
        text: str,
        tools: bool | SessionToolSelection = True,
    ) -> list[int]:
        rendered = self.tokenizer.apply_chat_template(
            [{"role": "system", "content": text}],
            tools=self.tool_block(tools),
            tokenize=False,
            enable_thinking=False,
        )
        return self.encode_text(rendered)

    def message_token_ids(self, role: str, text: str) -> list[int]:
        return self.encode_text(f"<|im_start|>{role}\n{text}<|im_end|>")

    def build_session_context(
        self,
        session_params: Mapping[str, object],
        *,
        mode: SessionMode,
        language: PromptLanguage = "en",
        memories: Sequence[str] = (),
        account_instructions: str = "",
    ) -> SessionPromptContext:
        """Resolve per-session prompt text, tool overrides, and memories from open params."""
        raw_instructions = session_params.get("instructions", "")
        if raw_instructions is None:
            instructions = ""
        elif (
            isinstance(raw_instructions, str)
            and len(raw_instructions) <= MAX_SESSION_INSTRUCTIONS_CHARS
        ):
            instructions = raw_instructions.strip()
        else:
            raise ValueError(
                f"instructions must be text of at most {MAX_SESSION_INSTRUCTIONS_CHARS} characters"
            )

        raw_base_prompt = session_params.get("base_prompt", True)
        if not isinstance(raw_base_prompt, bool) or (
            not raw_base_prompt and not instructions
        ):
            raise ValueError("base_prompt=False requires non-empty instructions")
        else:
            base_prompt = raw_base_prompt

        effective_memories: tuple[str, ...] = (
            () if instructions or self.suppress_memory_calls else tuple(memories)
        )
        parsed_tools = parse_session_tools(
            session_params.get("session_tools"), self.contract
        )
        raw_without = session_params.get("without_tools", [])
        contract_tool_names = {schema.name for schema in self.contract.tool_schemas}
        if (
            not isinstance(raw_without, list)
            or any(
                not isinstance(tool_name, str) or tool_name not in contract_tool_names
                for tool_name in raw_without
            )
            or (raw_without and not parsed_tools)
        ):
            raise ValueError(
                "without_tools must name contract tools and accompany session_tools"
            )
        else:
            without_tools = frozenset(raw_without)

        if instructions and self.display_only_memory:
            without_tools = without_tools | {"memory"}
        else:
            pass
        rendered_system = self.system_text(
            mode,
            effective_memories,
            language=language,
            account_instructions=account_instructions,
            instructions=instructions,
            base_prompt=base_prompt,
            without_delegate="delegate" in without_tools,
        )
        return SessionPromptContext(
            system_text=rendered_system,
            tool_selection=SessionToolSelection(
                tools=parsed_tools,
                without=without_tools,
            ),
            memories=effective_memories,
        )
