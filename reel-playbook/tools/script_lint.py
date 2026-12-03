#!/usr/bin/env python3
"""Anti-slop lint for narration scripts.

Thresholds come from 01_script_anatomy.md section 8b (calibrated on the reference reel).

Usage:
    python3 tools/script_lint.py path/to/script.txt [--wpm 175]

Input format: plain text. If any line starts with "VO:", only those lines are linted
(so a full shooting script with shot notes works). Otherwise every line is linted,
except blank lines and lines starting with "#", "[" or "//".

Exit code 0 = all hard checks pass, 1 = at least one FAIL.
Checks the tool cannot do (adjectives, open loops, planted rules) are listed as MANUAL.
"""
import argparse
import re
import statistics
import sys

BANNED = re.compile(
    r"in a world|little did|suddenly|everything changed|here'?s the (thing|twist|catch)|"
    r"imagine (if|a world)|wait for it|be careful what you wish|tapestry|symphony|ethereal|"
    r"crimson|cacophony|testament to|kind of|sort of|somehow|mind-?blowing|insane|"
    r"unbelievable|what happened next|you won'?t believe|follow for part|part 2 coming",
    re.I,
)
EMOTION = re.compile(
    r"\b(scared|afraid|terrified|terror|amazed|excited|thrilled|anxious|nervous(ly)?|"
    r"horrified|overwhelmed|felt|feels? (sad|happy|scared|afraid)|fear washed|dread filled|"
    r"heart (raced|pounded)|panic(ked)?)\b",
    re.I,
)
SIMILE = re.compile(r"\b(like (a|an|the|it'?s|it was|you)|as if|as though)\b", re.I)
LY_OK = {"only", "early", "family", "reply", "fly", "belly", "jelly", "holy", "ugly",
         "lonely", "silly", "friendly", "daily", "rely", "supply", "apply", "italy", "july",
         "lily", "sally", "molly", "billy", "ally", "bully", "curly", "hilly", "oily", "lovely"}
WORD = re.compile(r"[A-Za-z0-9']+")


def load(path):
    lines = open(path, encoding="utf-8").read().splitlines()
    vo = [l.split(":", 1)[1].strip() for l in lines if l.strip().upper().startswith("VO:")]
    if vo:
        return vo
    return [l.strip() for l in lines
            if l.strip() and not l.strip().startswith(("#", "[", "//"))]


def sentences(text):
    parts = re.split(r"(?<=[.!?])\s+|\n+", text)
    return [p.strip() for p in parts if WORD.search(p or "")]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("script")
    ap.add_argument("--wpm", type=float, default=175.0,
                    help="assumed delivery speed (reference reel averages ~172 overall)")
    a = ap.parse_args()

    text = "\n".join(load(a.script))
    sents = sentences(text)
    words = WORD.findall(text)
    n = len(words)
    if not n:
        print("No narration found.")
        return 1
    lens = [len(WORD.findall(s)) for s in sents]
    per100 = lambda k: k / n * 100
    ly = [w for w in words if w.lower().endswith("ly") and w.lower() not in LY_OK]
    hook_words = words[:20]
    hook_text = " ".join(hook_words)
    first_q = text.find("?")
    q_in_hook = first_q != -1 and len(WORD.findall(text[:first_q])) < 20
    est_sec = n / a.wpm * 60
    similes = SIMILE.findall(text)
    banned = sorted({m.group(0).lower() for m in BANNED.finditer(text)})
    emotions = sorted({m.group(0).lower() for m in EMOTION.finditer(text)})

    results = []
    def check(name, value, ok, target):
        results.append((("PASS" if ok else "FAIL"), name, value, target))

    check("Mean sentence length", f"{statistics.mean(lens):.2f} words", statistics.mean(lens) <= 7, "<= 7")
    check("Longest sentence", f"{max(lens)} words", max(lens) <= 14, "<= 14")
    short = sum(1 for l in lens if l < 5) / len(lens) * 100
    check("Sentences under 5 words", f"{short:.1f}%", short >= 25, ">= 25%")
    check("-ly adverbs per 100 words", f"{per100(len(ly)):.2f} {sorted(set(x.lower() for x in ly))[:8]}",
          per100(len(ly)) <= 2, "<= 2")
    allowed_similes = max(1, int(est_sec // 45))
    check("Similes", f"{len(similes)} (est. {est_sec:.0f}s)", len(similes) <= allowed_similes,
          f"<= 1 per 45s ({allowed_similes})")
    check("Narrator-voiced emotion words", f"{len(emotions)} {emotions}", not emotions, "0")
    check("Question marks in hook (first 20 words)", "yes" if q_in_hook else "no", not q_in_hook, "0")
    check("Question marks total", text.count("?"), text.count("?") <= 1, "<= 1")
    check("Banned strings", f"{len(banned)} {banned}", not banned, "0")

    width = max(len(r[1]) for r in results)
    print(f"Script: {a.script}")
    print(f"Sentences {len(sents)} | words {n} | est. narration {est_sec:.0f}s at {a.wpm:.0f} WPM")
    print(f"Hook (first 20 words): {hook_text}\n")
    for status, name, value, target in results:
        print(f"[{status}] {name.ljust(width)}  {value}  (target {target})")
    print("\nMANUAL checks (see 01_script_anatomy.md 8b/8c):")
    for m in ["Impossible premise stated within 7 s (~20 words)?",
              "Adjectives <= 5 per 100 words, max 1-2 plain adjectives per sentence?",
              "No stretch > 10 s without opening or closing a loop?",
              "<= 2 lines that duplicate on-screen text?",
              "A self-enacting line (delivery performs the content)?",
              "Climax rule planted >= 30 s before it fires?",
              "An unnarrated visual detail that humanises the stake?",
              "Ending returns to the device/object that started it?",
              "The premise turns on itself in one line?",
              "Ends on an action, not a lesson or a CTA?"]:
        print(f"  [ ] {m}")
    return 1 if any(r[0] == "FAIL" for r in results) else 0


if __name__ == "__main__":
    sys.exit(main())
