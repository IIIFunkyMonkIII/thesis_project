from __future__ import annotations

from dataclasses import dataclass, field
import secrets

import numpy as np


@dataclass(frozen=True)
class LLMGenerationConfig:
    model: str
    temperature: float = 0.0
    timeout_seconds: float | None = 120.0
    first_call_timeout_seconds: float | None = None
    keep_alive: float | str | None = "30m"


def default_controller_llm_config() -> LLMGenerationConfig:
    return LLMGenerationConfig(
        model="qwen2.5-coder:7b",
        temperature=0.0,
    )


def default_prompt_designer_llm_config() -> LLMGenerationConfig:
    return LLMGenerationConfig(
        model="gpt-oss:120b",
        temperature=0.2,
    )


@dataclass(frozen=True)
class RuntimeSeeds:
    root_seed: int
    simulator_seed: int
    mission_seed: int

    @classmethod
    def from_root_seed(cls, root_seed: int | None = None) -> "RuntimeSeeds":
        if root_seed is None:
            root_seed = secrets.randbits(30)

        seed_sequence = np.random.SeedSequence(int(root_seed))
        simulator_seed, mission_seed = (
            int(value)
            for value in seed_sequence.generate_state(2, dtype=np.uint32)
        )

        return cls(
            root_seed=int(root_seed),
            simulator_seed=simulator_seed,
            mission_seed=mission_seed,
        )


@dataclass(frozen=True)
class RuntimeConfig:
    seeds: RuntimeSeeds = field(default_factory=RuntimeSeeds.from_root_seed)
    controller_llm: LLMGenerationConfig = field(
        default_factory=default_controller_llm_config,
    )
    prompt_designer_llm: LLMGenerationConfig = field(
        default_factory=default_prompt_designer_llm_config,
    )

    @classmethod
    def from_root_seed(cls, root_seed: int | None = None) -> "RuntimeConfig":
        return cls(seeds=RuntimeSeeds.from_root_seed(root_seed))

    def make_mission_rng(self) -> np.random.Generator:
        return np.random.default_rng(self.seeds.mission_seed)
