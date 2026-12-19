"""Typed configuration models loaded from configs/pipeline.yaml."""

from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, Field


class LLMConfig(BaseModel):
    backend: Literal["mock", "openai_compatible"] = "mock"
    base_url: str = "http://localhost:8000/v1"
    api_key_env: str = "OPENAI_API_KEY"
    expansion_model: str = "Qwen/Qwen2.5-Coder-14B-Instruct"
    teacher_model: str = "Qwen/Qwen2.5-Coder-14B-Instruct"
    expansion_temperature: float = 0.9
    teacher_temperature: float = 0.7
    max_concurrency: int = Field(default=16, ge=1)
    max_retries: int = Field(default=4, ge=0)
    timeout_seconds: float = 60.0
    max_cost_usd: float = Field(default=5.0, ge=0.0)
    cost_per_1m_input_tokens: float = 0.0
    cost_per_1m_output_tokens: float = 0.0
    prompt_version: str = "v1"


class GenerationConfig(BaseModel):
    num_prompts: int = Field(default=30, ge=1)
    candidates_per_prompt: int = Field(default=4, ge=1)
    include_seed_prompts: bool = True


class HeuristicsConfig(BaseModel):
    min_question_chars: int = 12
    min_sql_chars: int = 15
    max_sql_chars: int = 1500
    min_distinct_4gram_ratio: float = 0.35


class PIISafetyConfig(BaseModel):
    use_presidio_if_installed: bool = False
    redact_pii: bool = True


class DedupConfig(BaseModel):
    minhash_threshold: float = 0.80
    minhash_num_perm: int = 128
    minhash_shingle_size: int = 3
    semantic_threshold: float = 0.90
    embedding_backend: Literal["tfidf", "sentence-transformers"] = "tfidf"
    embedding_model: str = "BAAI/bge-small-en-v1.5"


class DecontaminationConfig(BaseModel):
    heldout_path: str = "configs/heldout_eval.yaml"
    ngram_size: int = 10
    semantic_threshold: float = 0.85


class VerificationConfig(BaseModel):
    min_consensus: int = Field(default=2, ge=1)
    allow_empty_result: bool = False
    timeout_seconds: float = 5.0


class SamplingConfig(BaseModel):
    target_sft_size: int = Field(default=200, ge=1)
    selection_strategy: Literal["deita", "stratified"] = "stratified"
    diversity_max_cosine: float = 0.85
    val_ratio: float = Field(default=0.15, ge=0.0, lt=0.5)
    dpo_max_length_ratio: float = 2.5


class PipelineConfig(BaseModel):
    run_name: str = "run_v1"
    seed: int = 42
    output_dir: str = "artifacts/runs"
    cache_path: str = "cache/llm_cache.sqlite"
    llm: LLMConfig = Field(default_factory=LLMConfig)
    generation: GenerationConfig = Field(default_factory=GenerationConfig)
    heuristics: HeuristicsConfig = Field(default_factory=HeuristicsConfig)
    pii_safety: PIISafetyConfig = Field(default_factory=PIISafetyConfig)
    dedup: DedupConfig = Field(default_factory=DedupConfig)
    decontamination: DecontaminationConfig = Field(default_factory=DecontaminationConfig)
    verification: VerificationConfig = Field(default_factory=VerificationConfig)
    sampling: SamplingConfig = Field(default_factory=SamplingConfig)


def load_config(path: str | Path) -> PipelineConfig:
    """Read a YAML config file and validate it with Pydantic."""
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    return PipelineConfig(**raw)


def load_yaml(path: str | Path) -> dict:
    """Read any YAML helper file (seeds, taxonomy, personas, held-out eval)."""
    return yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
