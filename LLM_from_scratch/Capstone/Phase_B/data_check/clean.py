"""Clean TinyStories.

    clean_story(text) -> str      repair what can be repaired
    keep_story(text) -> bool      False for what cannot be repaired (call it on the cleaned text)
    drop_reason(text) -> str|None the rule that drops a story (None = keep)
    dedup(stories)                keeps the first copy of each story

Use:  for t in stories: t = clean_story(t); if keep_story(t): ...
Each rule is one small function. Ordinary story text is left alone.
"""
import hashlib
import re
from functools import lru_cache
from pathlib import Path

import ftfy

# ftfy: default settings, which are what we want:
#  - fixes mojibake ("donâ€™t" -> "don’t"),
#  - uncurl_quotes=True turns curly quotes into straight ones ("don’t" -> "don't"). The
#    ordinary stories already use straight quotes (curly ones are 0.002% of characters),
#    so this makes the whole data set agree and saves tokens on two spellings.
#  - also fixes HTML entities, \r\n, control characters, byte-order marks, ligatures.
FTFY = ftfy.TextFixerConfig()

MIN_WORDS = 20
MAX_WORDS = 800


# ---------- repairs (clean_story) ----------

NEEDS_FTFY = re.compile(r"[^\n\t -~]|&")  # anything but plain printable ASCII, or an HTML entity


def restore_lost_quote_byte(text):
    """A closing curly quote is the bytes E2 80 9D. cp1252 has no character for 9D, so it was lost
    and only "â€" is left. ftfy would turn "â€ " into a dagger, so repair it first."""
    return re.sub("\u00e2\u20ac(?![^\x00-\x7f])", '"', text)


def fix_encoding(text):
    """ftfy: mojibake, HTML entities, control characters, curly quotes."""
    if NEEDS_FTFY.search(text):
        return ftfy.fix_text(text, FTFY)
    return text


def fix_stray_A_circumflex(text):
    """"Â" left from a non-breaking space or a quote ("cookies!Â Mama", "heÂ'd"): drop the Â."""
    return re.sub("\u00c2(?=[\u00a0 '\"])", "", text)


def fix_whitespace(text):
    """Tabs, non-breaking and other odd spaces become spaces; zero-width characters go; no trailing spaces; no runs of spaces;
    at most one blank line; no space at the ends."""
    text = re.sub("[\u200b-\u200d\u2060\ufeff]", "", text)  # zero-width characters
    text = re.sub("[\t\u00a0\u2000-\u200a\u202f\u205f\u3000]", " ", text)  # tabs and odd spaces
    text = re.sub(r" +", " ", text)
    text = re.sub(r" *\n *", "\n", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


END_LINE = re.compile(r"\n+\s*(?:the end|end of (?:the )?story|<end of story>)[.!]?\s*$", re.I)


def strip_the_end(text):
    """Remove a final line like "The End." The story already ended; it is a template trailer."""
    return END_LINE.sub("", text)


def fix_missing_space(text):
    """"Mommy,what" -> "Mommy, what"; "hug.The" -> "hug. The". Needs two lowercase letters before
    the mark, so "Mr.", "e.g.", "U.S.", decimals and "3,000" are left alone."""
    text = re.sub(r"(?<=[a-z]{2})([,!?])(?=[A-Za-z])", r"\1 ", text)
    return re.sub(r"(?<=[a-z]{2})\.(?=[A-Z][a-z])", ". ", text)


def fix_doubled_punctuation(text):
    """".." -> "."  (three dots stay); "!\"." -> "!\""; ",," -> ","; "!." -> "!"; ",." -> "."."""
    text = re.sub(r"(?<!\.)\.\.(?!\.)", ".", text)
    text = re.sub(r'([!?]["\u201d]?)\.(?!\.)', r"\1", text)
    text = re.sub(r",{2,}", ",", text)
    return text.replace(",.", ".")


# Only function words are collapsed: "very very", "bye bye", "Bun Bun", "had had" are real.
DOUBLE_OK = "the a an and to of in on at for with was is he she it they his her i you we".split()
DOUBLED = re.compile(r"\b(" + "|".join(DOUBLE_OK) + r") \1\b", re.I)


def fix_doubled_words(text):
    """"the the" -> "the". Same word twice with one space; never across punctuation or a newline."""
    return DOUBLED.sub(r"\1", text)


@lru_cache(maxsize=1)
def english_words():
    return frozenset((Path(__file__).parent / "words.txt").read_text().split())


GLUED = re.compile(r"\b([a-z]{2,})([A-Z][a-z]+)\b")


def split_glued_words(text):
    """"andMaria" -> "and Maria" when the left part is a common word. Otherwise left as is
    (keep_story then drops the story)."""
    words = english_words()
    return GLUED.sub(lambda m: f"{m.group(1)} {m.group(2)}" if m.group(1) in words else m.group(0), text)


def clean_story(text):
    text = restore_lost_quote_byte(text)
    text = fix_encoding(text)
    text = fix_stray_A_circumflex(text)
    text = fix_whitespace(text)
    text = strip_the_end(text)
    text = fix_missing_space(text)
    text = fix_doubled_punctuation(text)
    text = fix_doubled_words(text)
    text = split_glued_words(text)
    return text


# ---------- drop rules (keep_story) ----------


def too_short(text):
    return len(text.split()) < MIN_WORDS


def too_long(text):
    return len(text.split()) > MAX_WORDS


BROKEN = re.compile("\u00e2\u20ac|[\u00c2\u00c3]|\ufffd|[\x00-\x08\x0b-\x1f\x7f-\x9f]")


def broken_encoding(text):
    """Mojibake or control characters that ftfy could not repair."""
    return bool(BROKEN.search(text))


def has_markup(text):
    """HTML tags, URLs, divider lines (---, ***, ###)."""
    return bool(re.search(r"</?[A-Za-z][^<>]{0,60}>|https?://|www\.|^\s*[-=_*#]{3,}\s*$", text, re.M))


STOP = frozenset("the a and to was he she they it of in his her that with on for had is but you said as at were".split())


def not_english(text):
    """More than 10% of the letters are not ASCII, or under 15% of the words are common English words."""
    letters = [c for c in text if c.isalpha()]
    if not letters:
        return True
    if sum(ord(c) > 127 for c in letters) / len(letters) > 0.10:
        return True
    words = text.lower().split()
    return len(words) >= 20 and sum(w in STOP for w in words) / len(words) < 0.15


META = re.compile(
    r"(^|\n)\s*(Words|Summary|Features|Story|Random sentence|Sentence|Title|Moral|Plot|Characters|Setting|Theme|Prompt|Instruction|Credits)\s*:"
    r"|\bAs an AI\b|\blanguage model\b"
    r"|\bThe (bad|good|happy|sad) ending\b|\bsetup and payoff\b|\bpayoff\b"
    r"|^\s*\d{1,2}[.)]\s|\n\s*\d{1,2}[.)]\s|\b(?:Story|Chapter|Part) \d+\b",
    re.I,
)


def leaked_meta_text(text):
    """Prompt labels ("Words:", "Moral:"), assistant talk, template phrases, numbered lists."""
    return bool(META.search(text))


def cut_off(text):
    """The last character is not a sentence end or a closing quote."""
    t = text.rstrip()
    return not t or t[-1] not in ".!?\"')*"


def true_as_name(text):
    """The word "True" in capitals in the middle of a sentence: a generation bug ("a huge True")."""
    return bool(re.search(r"[a-z,;]\s+True\b|\b(?:a|the|so|very) True\b|\bnamed True\b", text))


def bad_start(text):
    """Does not begin with a capital letter or a quote (the start was cut off)."""
    return not (text[:1].isupper() or text[:1] in "\"'")


def glued_words_left(text):
    return bool(re.search(r"\b[a-z]{2,}[A-Z][a-z]+\b", text))


def repeated_loop(text):
    """One sentence of 6+ words that occurs 4 or more times."""
    counts = {}
    for s in re.split(r"(?<=[.!?])\s+", text):
        if len(s.split()) >= 6:
            counts[s] = counts.get(s, 0) + 1
    return any(n >= 4 for n in counts.values())


# order matters only for the report (first rule that fires is the one counted)
RULES = [
    ("too short", too_short),
    ("too long", too_long),
    ("broken encoding left", broken_encoding),
    ("markup / url / divider", has_markup),
    ("not English", not_english),
    ("leaked meta text / numbering", leaked_meta_text),
    ("cut off", cut_off),
    ("'True' used as a name", true_as_name),
    ("bad start", bad_start),
    ("glued words left", glued_words_left),
    ("repeated-sentence loop", repeated_loop),
]


def drop_reason(text):
    for name, rule in RULES:
        if rule(text):
            return name
    return None


def keep_story(text):
    return drop_reason(text) is None


# ---------- exact duplicates ----------


def story_key(text):
    return hashlib.md5(" ".join(text.split()).encode()).digest()


def dedup(stories):
    """Yield each story once, the first copy (compared after whitespace normalisation)."""
    seen = set()
    for text in stories:
        key = story_key(text)
        if key not in seen:
            seen.add(key)
            yield text
