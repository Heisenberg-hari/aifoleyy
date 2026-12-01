"""Local licence-tracked SFX library index, CLAP matcher, feedback ML reranker, and Freesound CC0."""

from backend.retrieval.clap_matcher import ClapSFXMatcher
from backend.retrieval.feedback_model import FeedbackReranker
from backend.retrieval.freesound_client import load_freesound_key, search_freesound_cc0
from backend.retrieval.sfx_index import (
    SFXAsset,
    SFXLibraryIndex,
    ensure_kinetic_sfx_pack,
    ensure_starter_sfx_library,
    index_custom_sfx_folder,
)

__all__ = [
    "ClapSFXMatcher",
    "FeedbackReranker",
    "SFXAsset",
    "SFXLibraryIndex",
    "ensure_kinetic_sfx_pack",
    "ensure_starter_sfx_library",
    "index_custom_sfx_folder",
    "load_freesound_key",
    "search_freesound_cc0",
]
