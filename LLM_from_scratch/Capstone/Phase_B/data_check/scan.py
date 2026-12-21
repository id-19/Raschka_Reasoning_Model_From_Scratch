"""Scan TinyStories for data-quality problems (single process, one pass).

    uv run --no-sync python data_check/scan.py            # raw data -> scan_before.json
    uv run --no-sync python data_check/scan.py --after    # after clean.py -> scan_after.json
    uv run --no-sync python data_check/scan.py --report   # write REPORT.md from both json files

Every category is a function (text -> snippet or None). Counts are stories, not occurrences.
"""
import glob
import hashlib
import json
import re
import sys
import time
from collections import Counter
from pathlib import Path

import ftfy
import pyarrow.parquet as pq

HERE = Path(__file__).parent
DATA = glob.glob("/Users/id19/.cache/huggingface/hub/datasets--roneneldan--TinyStories/snapshots/*/data/")[0]
FILES = sorted(glob.glob(DATA + "train-*.parquet")) + sorted(glob.glob(DATA + "validation-*.parquet"))
SHORT_WORDS = 20
SAMPLE_EVERY = 3  # the slower regex checks run on every 3rd story (row % 3 == 0); counts are scaled x3
LONG_WORDS = 800
EXAMPLES = 3
AFTER_EVERY = 4  # the --after pass looks at every 4th story only (clean_story is slow); counts are scaled x4

# ---------- small helpers ----------


def snip(text, m, width=40):
    """Short snippet around a regex match."""
    a, b = max(0, m.start() - width), min(len(text), m.end() + width)
    return text[a:b].replace("\n", "\\n")


def regex_check(pattern, flags=0):
    rx = re.compile(pattern, flags)

    def check(text):
        m = rx.search(text)
        return snip(text, m) if m else None

    return check


STOP = frozenset("the a and to was he she they it of in his her that with on for had is but you said as at were".split())
SENT_SPLIT = re.compile(r"(?<=[.!?])\s+")
WORD = re.compile(r"[A-Za-z']+")


# ---------- per-story checks (plain, one per category) ----------

def check_non_english(text):
    """Non-ASCII letters > 10%, or hardly any common English words."""
    letters = [c for c in text if c.isalpha()]
    if not letters:
        return text[:80]
    non_ascii = sum(1 for c in letters if ord(c) > 127)
    if non_ascii / len(letters) > 0.10:
        return text[:80].replace("\n", "\\n")
    words = text.lower().split()
    if len(words) >= 20 and sum(w in STOP for w in words) / len(words) < 0.15:
        return text[:80].replace("\n", "\\n")
    return None


def check_cut_off(text):
    t = text.rstrip()
    if not t or t[-1] in ".!?\"'\u201d\u2019)*":
        return None
    return "..." + t[-60:].replace("\n", "\\n")


def check_repeated_sentences(text):
    sents = [s.strip() for s in SENT_SPLIT.split(text)]
    counts = Counter(s for s in sents if len(s.split()) >= 6)
    if counts:
        s, n = counts.most_common(1)[0]
        if n >= 3:
            return f"x{n}: {s[:70]}"
    return None


def check_starts_lowercase(text):
    t = text.lstrip()
    if t and not (t[0].isupper() or t[0] in "\"'\u201c\u2018"):
        return t[:60].replace("\n", "\\n")
    return None


def check_odd_quotes(text):
    if text.count('"') % 2 == 1:
        i = text.rfind('"')
        return text[max(0, i - 40): i + 40].replace("\n", "\\n")
    return None


def check_numbering(text):
    m = re.search(r"^\s*(\d{1,2}[.)]|Story \d+|Chapter \d+|Part \d+)\s", text, re.M)
    if m:
        return snip(text, m)
    if len(re.findall(r"Once upon a time", text)) >= 2:
        i = text.find("Once upon a time", text.find("Once upon a time") + 5)
        return text[max(0, i - 40): i + 40].replace("\n", "\\n")
    return None


def check_words_lines(text):
    return regex_check(r"(^|\n)\s*(Words|Summary|Features|Story|Random sentence|Sentence|Title|Moral|Plot|Characters|Setting|Theme|Prompt|Instruction|Dialogue|Conflict|BadEnding|Foreshadowing|TwistPlot|MoralValue)\s*:", re.I)(text)


check_the_end = regex_check(r"\n\s*(The End|THE END|the end|End of story|The end)\.?\s*$")
check_as_ai = regex_check(r"\bAs an AI\b|\bAs a language model\b|\bI'm sorry,? but\b|\bI cannot\b.{0,40}\b(story|write)", re.I)
check_html_entity = regex_check(r"&(?:[A-Za-z]{2,8}|#\d{1,5}|#x[0-9A-Fa-f]{1,4});")
check_html_tag = regex_check(r"</?[A-Za-z][A-Za-z0-9]*(?:\s[^<>]{0,60})?/?>")
check_control = regex_check(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f-\x9f]")
check_replacement = regex_check("\ufffd")
check_tab = regex_check(r"\t")
check_cr = regex_check(r"\r")
check_space_run = regex_check(r"[^\S\n]{2,}")
check_newlines3 = regex_check(r"\n{3,}")
check_edge_space = lambda t: repr(t[:30]) + "..." + repr(t[-30:]) if t != t.strip() else None
check_trailing_line_space = regex_check(r"[ \t]+\n")
check_leftover_aeuro = regex_check("\u00e2\u20ac")  # "â€" still in the text
check_stray_A_tilde = regex_check("[\u00c2\u00c3][\u0080-\u00bf\u00a0-\u00ff]?")  # Â / Ã followed by a symbol: other mojibake
check_unicode_space = regex_check("[\u00a0\u2000-\u200f\u2028\u2029\u202f\u205f\u3000\ufeff]")
check_url_email = regex_check(r"https?://|www\.|\b[\w.]+@[\w.]+\.[a-z]{2,}\b")
check_all_caps_words = regex_check(r"(?:\b[A-Z]{3,}\b\s+){6,}")
check_dashes_lines = regex_check(r"^\s*[-=_*#]{3,}\s*$", re.M)


check_true_word = regex_check(r"[a-z,;]\s+True\b|\b(?:a|the|so|very) True\b")
check_bad_ending_meta = regex_check(r"\bThe (?:bad|good|happy|sad) ending\b|\bsetup and payoff\b|\bpayoff\b|\bforeshadow", re.I)
check_script_lines = regex_check(r"^\s*[A-Z][A-Za-z]{1,12}:\s*[\"\u201c]", re.M)
check_missing_space = regex_check(r"[a-z]{2}[,!?][A-Za-z]{2}|[a-z]{2}\.[A-Z][a-z]|\b(?:and|the|to|she|he|a)[A-Z][a-z]{2,}|[a-z]'s[a-z]{3,}")
check_doubled_word = regex_check(r"\b([A-Za-z]{2,})\s+\1\b", re.I)
check_doubled_punct = regex_check(r"(?<!\.)\.\.(?!\.)|[!?]\.|,,|\.,|!\"\.|,\.|;;")
check_stray_A_nbsp = regex_check("\u00c2")
DARK = re.compile(r"\b(?:die[sd]?|dead|death|kill(?:s|ed|ing)?|murder\w*|gun|guns|pistol|rifle|shot|kidnap\w*|drown\w*|wine|beer|cigarette\w*|suicide|blood\w*)\b", re.I)
check_dark = lambda text: (lambda m: snip(text, m) if m else None)(DARK.search(text))

# categories that run on every story, in report order
CHEAP = [
    ("html entity (&amp; &#39; ...)", check_html_entity, False),
    ("html tag (<br> ...)", check_html_tag, False),
    ("control character (incl. C1)", check_control, False),
    ("replacement char U+FFFD", check_replacement, False),
    ("tab", check_tab, False),
    ("carriage return", check_cr, False),
    ("run of 2+ spaces", check_space_run, True),
    ("3+ newlines", check_newlines3, False),
    ("leading/trailing whitespace", check_edge_space, False),
    ("space before newline", check_trailing_line_space, False),
    ("unicode/invisible space", check_unicode_space, False),
    ("leftover 'a-euro' (U+00E2 U+20AC)", check_leftover_aeuro, False),
    ("stray U+00C2/U+00C3 (other mojibake)", check_stray_A_tilde, False),
    ("meta lines (Words:, Summary:, Features:, ...)", check_words_lines, True),
    ("'The end' trailer line", check_the_end, False),
    ("'As an AI' / refusal text", check_as_ai, True),
    ("several stories or numbering", check_numbering, False),
    ("cut off (no closing punctuation)", check_cut_off, False),
    ("starts lowercase / odd start", check_starts_lowercase, False),
    ("odd number of straight double quotes", check_odd_quotes, False),
    ("repeated sentence (>=3x, >=6 words)", check_repeated_sentences, True),
    ("mostly non-English / non-Latin", check_non_english, True),
    ("url or email", check_url_email, True),
    ("capitalised 'True' mid-sentence (name/adjective bug)", check_true_word, True),
    ("meta phrasing (The bad/good ending, payoff, foreshadow)", check_bad_ending_meta, True),
    ("script-format lines (Mom: \"...\")", check_script_lines, False),
    ("missing space (Mommy,what / andMaria)", check_missing_space, True),
    ("doubled word (the the)", check_doubled_word, True),
    ("doubled/odd punctuation (.. !\". ,,)", check_doubled_punct, True),
    ("stray U+00C2 (nbsp mojibake)", check_stray_A_nbsp, False),
    ("TAG ONLY: dark-content keyword (death/gun/wine/...)", check_dark, True),
    ("shouting caps (6+ all-caps words in a row)", check_all_caps_words, True),
    ("divider lines (---, ***, ###)", check_dashes_lines, False),
]


def needs_ftfy(text):
    """ftfy can only change text that is non-ASCII, has '&', or has control characters."""
    return (not text.isascii()) or "&" in text or "\x1b" in text or "\r" in text or "\x00" in text


def ftfy_steps(text):
    """Return (changed, steps) from ftfy.fix_and_explain."""
    if not needs_ftfy(text):
        return False, None
    fixed = ftfy.fix_and_explain(text)
    if fixed.text == text:
        return False, None
    return True, fixed.explanation or []


# ---------- the pass ----------


def load_stories():
    """Yield (file_index, row, text) for all files, one file at a time."""
    for fi, path in enumerate(FILES):
        col = pq.read_table(path, columns=["text"]).column("text")
        name = Path(path).name.split("-00000")[0] + f"#{fi}"
        for row, text in enumerate(col.to_pylist()):
            yield name, row, text


def norm_hash(text):
    t = " ".join(text.split())
    return hashlib.md5(t.encode()).digest()[:8]


def run(after):
    if after:
        sys.path.insert(0, str(HERE))
        import clean

    counts = Counter()
    examples = {}
    nonascii = Counter()
    ftfy_fix_counts = Counter()
    ftfy_examples = {}
    seen = {}
    dup_extra = 0
    dup_groups = Counter()
    dup_examples = []
    val_in_train = 0
    drops = Counter()
    pairs = []
    n = 0
    words_hist = Counter()
    word_counts_long = []
    t0 = time.time()
    train_hashes = set()
    short_n = long_n = 0

    def hit(cat, name, row, snippet):
        counts[cat] += 1
        ex = examples.setdefault(cat, [])
        if len(ex) < EXAMPLES:
            snippet = snippet() if callable(snippet) else snippet
            ex.append(f"{name} row {row}: {snippet}")

    for name, row, raw in load_stories():
        if after and row % AFTER_EVERY:
            continue
        n += 1
        text = raw
        if after:
            text = clean.clean_story(raw)
            reason = clean.drop_reason(text)
            if reason:
                drops[reason] += 1
                continue
            if text != raw and len(pairs) < 3000 and "".join(raw.split()) != "".join(text.split()) and row % 97 == 0:
                pairs.append((name, row, raw, text))
        is_val = name.startswith("validation")

        # non-ASCII characters
        if not text.isascii():
            nonascii.update(re.findall(r"[^\x00-\x7f]", text))

        # ftfy
        changed, steps = ftfy_steps(text)
        if changed:
            actions = [f"{a}:{p}" if p else a for a, p in steps]
            hit("ftfy would change the text", name, row, lambda: _diff_snip(text))
            if any(a in ("encode", "decode") for a, _ in steps):
                hit("mojibake (ftfy encode/decode fix)", name, row, lambda: _diff_snip(text))
            for a in set(actions):
                ftfy_fix_counts[a] += 1
                ftfy_examples.setdefault(a, [])
                if len(ftfy_examples[a]) < EXAMPLES:
                    ftfy_examples[a].append(f"{name} row {row}: {_diff_snip(text)}")

        # cheap checks
        for cat, fn, sampled in CHEAP:
            if sampled and row % SAMPLE_EVERY:
                continue
            s = fn(text)
            if s is not None:
                hit(cat, name, row, s)

        # length
        nw = len(text.split())
        if nw < SHORT_WORDS:
            short_n += 1
            hit(f"very short (<{SHORT_WORDS} words)", name, row, text[:80].replace("\n", "\\n"))
        if nw > LONG_WORDS:
            long_n += 1
            hit(f"very long (>{LONG_WORDS} words)", name, row, f"{nw} words: " + text[:60].replace("\n", "\\n"))
        words_hist[min(nw // 50, 40)] += 1

        if after:
            continue  # duplicates are only counted on the raw pass (a 1-in-4 sample cannot see them)
        # duplicates (hash after whitespace normalisation)
        h = norm_hash(text)
        if is_val:
            if h in train_hashes:
                val_in_train += 1
                hit("validation story also in train", name, row, text[:80].replace("\n", "\\n"))
        else:
            train_hashes.add(h)
        if h in seen:
            dup_extra += 1
            dup_groups[h] += 1
            hit("exact duplicate (2nd+ copy, train+val)", name, row, f"copy of {seen[h]}: " + text[:60].replace("\n", "\\n"))
        else:
            seen[h] = f"{name} row {row}"

        if n % 200000 == 0:
            print(f"  {n} stories, {time.time() - t0:.0f}s", flush=True)

    for cat, fn, sampled in CHEAP:
        if sampled and cat in counts:
            counts[cat] *= SAMPLE_EVERY
            counts[cat + " [est. x3 sample]"] = counts.pop(cat)
            examples[cat + " [est. x3 sample]"] = examples.pop(cat)
    if after:
        k = AFTER_EVERY
        n, counts, nonascii, ftfy_fix_counts = n * k, Counter({c: v * k for c, v in counts.items()}), Counter({c: v * k for c, v in nonascii.items()}), Counter({c: v * k for c, v in ftfy_fix_counts.items()})
        drops = Counter({c: v * k for c, v in drops.items()})
    copies = Counter(dup_groups.values())  # extra copies -> number of groups
    out = {
        "stories": n,
        "kept": n - sum(drops.values()),
        "counts": dict(counts),
        "examples": examples,
        "nonascii_top": nonascii.most_common(50),
        "ftfy_fix_counts": dict(ftfy_fix_counts),
        "ftfy_examples": ftfy_examples,
        "dup_groups": len(dup_groups),
        "dup_max_copies": (max(dup_groups.values()) + 1) if dup_groups else 1,
        "dup_copy_hist": {str(k + 1): v for k, v in sorted(copies.items())[:8]},
        "drops": dict(drops),
        "pairs": pairs,
        "words_hist": dict(words_hist),
        "seconds": time.time() - t0,
    }
    path = HERE / ("scan_after.json" if after else "scan_before.json")
    path.write_text(json.dumps(out, indent=1, ensure_ascii=False))
    print(f"done in {out['seconds']:.0f}s -> {path}")


def _diff_snip(text):
    """Snippet around the first place where ftfy changes the text."""
    fixed = ftfy.fix_text(text)
    i = 0
    while i < min(len(text), len(fixed)) and text[i] == fixed[i]:
        i += 1
    a = max(0, i - 25)
    return (text[a: i + 35] + "  =>  " + fixed[a: i + 30]).replace("\n", "\\n")


# ---------- report ----------


def pct(n, total):
    return f"{100 * n / total:.3f}%"


def report():
    before = json.loads((HERE / "scan_before.json").read_text())
    after_path = HERE / "scan_after.json"
    after = json.loads(after_path.read_text()) if after_path.exists() else None
    N = before["stories"]
    L = ["# TinyStories data-quality report", "",
         f"Stories scanned: {N:,} (4 train files + validation). Single process, {before['seconds']:.0f}s for the raw pass.",
         "Counts are stories (a story is counted once per category). Percentages are of all stories.", "",
         "Sampling: the raw pass checked every story exactly, except the slower regex checks (rows marked [est. x3 sample]), which ran on every 3rd story and are scaled x3. "
         "The after-cleaning pass (clean_story is slow) ran on every 4th story (row % 4 == 0) and every count is scaled x4 (x12 for the [est.] rows), so after-numbers are estimates (+/- a few %); "
         "duplicates are only counted on the raw pass.", ""]
    L += ["## Category table", "", "| category | before | % | after cleaning | % |", "|---|---:|---:|---:|---:|"]
    cats = sorted(before["counts"], key=lambda c: -before["counts"][c])
    for c in cats:
        b = before["counts"][c]
        if after and ("duplicate" in c or "also in train" in c):
            L.append(f"| {c} | {b:,} | {pct(b, N)} | n/a (dedup helper removes them) | - |")
        elif after:
            a = after["counts"].get(c, 0)
            L.append(f"| {c} | {b:,} | {pct(b, N)} | {a:,} | {pct(a, after['kept'])} |")
        else:
            L.append(f"| {c} | {b:,} | {pct(b, N)} | - | - |")
    if after:
        extra = [c for c in after["counts"] if c not in before["counts"]]
        for c in extra:
            L.append(f"| {c} | 0 | 0% | {after['counts'][c]:,} | {pct(after['counts'][c], after['kept'])} |")
        L += ["", f"After-cleaning percentages are of the {after['kept']:,} kept stories "
              f"(raw {N:,}; dropped {N - after['kept']:,} = {pct(N - after['kept'], N)})."]
    L += ["", f"Duplicates: {before['dup_groups']:,} duplicated stories; most copies of one story: {before['dup_max_copies']}. "
          f"Groups by number of copies: {before['dup_copy_hist']}.", ""]
    if after:
        L += ["## Dropped by keep_story (in order of the rules)", "", "| rule | stories | % of all |", "|---|---:|---:|"]
        for k, v in sorted(after["drops"].items(), key=lambda kv: -kv[1]):
            L.append(f"| {k} | {v:,} | {pct(v, N)} |")
        L.append("")
    L += ["## ftfy fixes that fire (raw data; stories flagged by ftfy)", "", "| fix | stories |", "|---|---:|"]
    for k, v in sorted(before["ftfy_fix_counts"].items(), key=lambda kv: -kv[1]):
        L.append(f"| {k} | {v:,} |")
    L += ["", "Examples per fix (text => ftfy output):", ""]
    for k, ex in before["ftfy_examples"].items():
        L.append(f"- `{k}`")
        L += [f"  - `{e}`" for e in ex]
    L += ["", "## Non-ASCII characters (top 50, raw data, total occurrences)", ""]
    L.append(" ".join(f"`{c}`(U+{ord(c):04X}):{n:,}" for c, n in before["nonascii_top"]))
    if after:
        L += ["", "### After cleaning (top 50)", ""]
        L.append(" ".join(f"`{c}`(U+{ord(c):04X}):{n:,}" for c, n in after["nonascii_top"]))
    L += ["", "## Examples (raw data)", ""]
    for c in cats:
        L.append(f"- **{c}**")
        L += [f"  - `{e}`" for e in before["examples"][c]]
    if after:
        L += ["", "## Before / after pairs for repaired stories (changed text around the first difference)", ""]
        import difflib
        shown = 0
        for name, row, raw, text in after["pairs"]:
            sm = difflib.SequenceMatcher(None, raw, text, autojunk=False)
            ops = [o for o in sm.get_opcodes() if o[0] != "equal"]
            if not ops or "".join(raw.split()) == "".join(text.split()):
                continue  # only whitespace changed: not interesting
            _, i1, i2, j1, j2 = ops[0]
            a = max(0, i1 - 25)
            L.append(f"{shown + 1}. {name} row {row} ({len(ops)} edits): `{raw[a:i2 + 20]!r}` => `{text[max(0, j1 - 25):j2 + 20]!r}`".replace("\n", " "))
            shown += 1
            if shown == 10:
                break
        L += ["", "## Examples after cleaning (what is still flagged)", ""]
        for c in sorted(after["counts"], key=lambda c: -after["counts"][c]):
            L.append(f"- **{c}**")
            L += [f"  - `{e}`" for e in after["examples"][c]]

    L += ["", "## Decisions and caveats", "",
          "- ftfy 6.3.1, default settings. uncurl_quotes=True: \"donâ€™t\" becomes `don't` (straight apostrophe). Ordinary stories already use straight quotes, so curly ones would be a second spelling.",
          "- ftfy alone is not enough: about half of the 'â€' stories have a closing quote whose last byte was lost (\"â€\" + space). ftfy turns that into a dagger. clean.py repairs it to a straight double quote first.",
          "- Trailing spaces before a newline are in 35% of stories (\" \\n\\n\"). They are stripped; this is whitespace only.",
          "- A final 'The End' line (3%) is stripped, not the story dropped. Stories that still do not end in punctuation are dropped as cut off.",
          "- Exact duplicates (15%, one story has 230 copies) are removed by `clean.dedup`, keeping the first copy. 6,601 validation stories (30% of validation) also occur in train: the validation loss is optimistic until they are removed from one side.",
          "- Kept on purpose: script-format lines (Mom: \"...\"), dark-content keywords (tag only; count above is from a narrow keyword list and a 1-in-3 sample, so smaller than the readers' 4%).",
          "- Garbled sentences (~2%) cannot be caught by rules. `ppl_filter.py` flags the stories with the worst per-token loss under a trained checkpoint (tested on a tiny random model only). "
          "Caveats: it also removes rare-but-fine stories (unusual names, long dialogue, rare words), and it interacts with the curriculum difficulty score, because it removes exactly the hardest stories. "
          "Read a sample of the flagged stories (and of stories just below the cutoff) before using it.",
          ]
    (HERE / "REPORT.md").write_text("\n".join(L) + "\n")
    print("wrote", HERE / "REPORT.md")


if __name__ == "__main__":
    if "--report" in sys.argv:
        report()
    else:
        run("--after" in sys.argv)
