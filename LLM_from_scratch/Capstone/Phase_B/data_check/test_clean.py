"""Tests for clean.py.  Run from Phase_B: uv run --no-sync python data_check/test_clean.py"""
import random
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

import clean
import scan

GOOD = "Once upon a time there was a little girl named Lily. She loved to play outside with her dog every day, and they were very happy together all the time. One day it rained."


# ---- encoding ----

def test_mojibake_apostrophe_becomes_straight():
    # ftfy default uncurl_quotes=True: "donâ€™t" -> "don't" (straight, like the rest of the data)
    assert clean.clean_story(GOOD + " She said donâ€™t go.") == GOOD + " She said don't go."


def test_mojibake_double_quotes():
    out = clean.clean_story(GOOD + ' He said, â€œHello!â€ and left.')
    assert out.endswith('He said, "Hello!" and left.')


def test_lost_closing_quote_byte():
    # the closing quote lost its last byte: "â€" then a space (ftfy alone would make a dagger)
    out = clean.clean_story(GOOD + " â€œHiâ€ she said.")
    assert '"Hi"' in out and "\u2020" not in out and "\u00e2" not in out


def test_emdash_mojibake():
    assert "\u2014" in clean.clean_story(GOOD + " He ranâ€” fast.") or "-" in clean.clean_story(GOOD + " He ranâ€” fast.")


def test_stray_A_circumflex():
    assert clean.clean_story(GOOD + " cookies!\u00c2 Mama came.").endswith("cookies! Mama came.")


def test_html_entity():
    assert "James's" in clean.clean_story(GOOD + " James&rsquo;s eyes.")


def test_still_broken_encoding_is_dropped():
    assert clean.broken_encoding("Hello \u00e2\u20ac\u00a1 there") and not clean.keep_story(GOOD + " \ufffd")


# ---- whitespace ----

def test_whitespace():
    messy = "One day.  \tHe\u00a0ran. \n\n\n\nThe  next day.   \nEnd."
    assert clean.fix_whitespace(messy) == "One day. He ran.\n\nThe next day.\nEnd."


def test_zero_width_and_odd_spaces():
    assert clean.fix_whitespace("a\u200bb c\u2009d\u3000e") == "ab c d e"


def test_the_end_trailer_removed():
    assert clean.strip_the_end("He slept.\n\nThe End.") == "He slept."
    assert clean.strip_the_end("He slept.\n\nTHE END") == "He slept."
    assert clean.strip_the_end("He said the end is near.") == "He said the end is near."


# ---- punctuation and spacing ----

def test_missing_space():
    assert clean.fix_missing_space("Mommy,what is it? Yes!Go. hug.The man") == "Mommy, what is it? Yes! Go. hug. The man"


def test_missing_space_leaves_ordinary_text():
    for ok in ["Mr.Smith", "e.g. this", "3,000 people", "U.S.A", "It cost 2.5 dollars", 'He said, "Hi."']:
        assert clean.fix_missing_space(ok) == ok


def test_doubled_punctuation():
    assert clean.fix_doubled_punctuation('He ran.. fast!". Wow!. Ok,, yes... fine') == 'He ran. fast!" Wow! Ok, yes... fine'


def test_doubled_words():
    assert clean.fix_doubled_words("He went to the the park and The the end.") == "He went to the park and The end."


def test_real_repeats_are_kept():
    for ok in ["Bun Bun woke up", "he had had enough", "a very very big dog", "bye bye"]:
        assert clean.fix_doubled_words(ok) == ok


def test_doubled_words_not_across_sentences():
    assert clean.fix_doubled_words("It was in the end. The end came.") == "It was in the end. The end came."


def test_glued_words():
    assert clean.split_glued_words("She saw andMaria there") == "She saw and Maria there"
    assert clean.split_glued_words("McDonald and YouTube") == "McDonald and YouTube"
    assert clean.glued_words_left("xqzTom is here")  # left part is not a word: stays glued, story dropped


# ---- drop rules ----

def test_good_story_kept():
    assert clean.keep_story(GOOD)


def test_too_short_and_too_long():
    assert not clean.keep_story("Tom ran.")
    assert not clean.keep_story("Tom ran. " * 500)  # long (and a loop)


def test_cut_off():
    assert not clean.keep_story(GOOD[:-1] + " and then she")
    assert clean.keep_story(GOOD[:-1] + '."')


def test_not_english():
    assert not clean.keep_story("\u5df4\u6069\u548c\u827e\u7c73\u8389 " * 30)
    assert not clean.keep_story("El nino fue a la escuela con su madre y su padre para jugar en el parque grande. " * 3)


def test_meta_text():
    for bad in [GOOD + "\n\nMoral: be kind.", "Words: dog, run\n\n" + GOOD, "As an AI, I cannot. " + GOOD,
                GOOD + " The bad ending was that she was never seen again.", "1. " + GOOD]:
        assert not clean.keep_story(bad), bad


def test_true_as_name():
    assert not clean.keep_story(GOOD + " There was a True who was fit and strong.")
    assert clean.keep_story("True love is kind. " + GOOD)


def test_markup_and_url():
    assert not clean.keep_story(GOOD + " <br> ")
    assert not clean.keep_story(GOOD + " see http://example.com/x.")


def test_bad_start_and_loop():
    assert not clean.keep_story("and then she went home. " + GOOD)
    assert not clean.keep_story(GOOD + " She wanted to touch the rainbow." * 4)


def test_script_lines_and_dark_content_are_kept():
    assert clean.keep_story(GOOD + '\n\nLily: "Hello Dad!"\n\nDad: "Hi Lily."')
    assert clean.keep_story(GOOD[:-1] + ". The old dog died and they were sad.")


def test_dedup_keeps_first():
    out = list(clean.dedup(["A b  c.", "A b c.", "x", "A b c."]))
    assert out == ["A b  c.", "x"]


# ---- ordinary text is not changed ----

def looks_clean(t):
    return (t.isascii() and not re.search(r"[ \t]\n|  |\.\.|,,|\bthe the\b|\t|\r|&", t) and t == t.strip()
            and not re.search(r"(?i)the end|[a-z]{2}[,!?.][A-Za-z]", t))


def test_200_random_clean_stories_unchanged():
    from itertools import islice

    import pyarrow.parquet as pq
    stories = pq.read_table(scan.FILES[-1], columns=["text"]).column("text").to_pylist()
    random.Random(0).shuffle(stories)
    chosen = list(islice((t for t in stories if looks_clean(t)), 200))
    assert len(chosen) == 200
    changed = [t for t in chosen if clean.clean_story(t) != t]
    assert not changed, changed[:2]


if __name__ == "__main__":
    failed = 0
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            try:
                fn()
                print("ok  ", name)
            except Exception as e:  # report and go on
                failed += 1
                print("FAIL", name, repr(e)[:300])
    print(f"{failed} failed")
    sys.exit(1 if failed else 0)
