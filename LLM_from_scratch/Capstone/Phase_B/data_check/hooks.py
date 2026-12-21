"""Settings hooks for cleaned training data ("module:function" in settings.json).

    "transform": "data_check.hooks:clean"                   clean every story (clean.clean_story)
    "skip": "data_check.hooks:drop_bad"                     leave out stories that keep_story rejects
    "skip": "data_check.hooks:drop_bad_or_reserved"         the same, and the study's reserved stories

The train / validation split and the reserved rule look at the RAW text, so they pick the same stories
whether or not the text is cleaned. A skip function with on_raw = True gets the raw text (data_loader.py).
"""
from functools import lru_cache

from data_check.clean import clean_story, keep_story
from learning_dynamics.split import is_reserved


@lru_cache(maxsize=4)
def clean(raw):
    """clean_story, remembered for the last few stories: the transform and the skip rule both need it."""
    return clean_story(raw)


def drop_bad(text):
    """True (leave the story out) when keep_story rejects the cleaned text."""
    return not keep_story(text)


def drop_bad_or_reserved(raw):
    """True when the raw story is reserved for the later experiment, or its cleaned text is rejected."""
    return is_reserved(raw) or not keep_story(clean(raw))


drop_bad_or_reserved.on_raw = True
