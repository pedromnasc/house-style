# Twitter/X thread draft — house-style study

Distribution notes (from the research):
- **Post as a native thread, not a link.** X suppresses external-link reach. Put the finding + chart natively; drop the post/repo link in the LAST tweet (or first reply), never in tweet 1.
- **Tweet 1 is 90% of the outcome.** It must stand alone as a screenshot. Finding first, method later. Test 2–3 versions of tweet 1 before posting.
- **Timing:** US weekday morning ET (Tue–Thu) catches the US + EU AI crowd. Avoid Fri/weekend for research content.
- **Seeding:** ask 1–2 genuinely relevant people in advance if they'd quote-tweet it; a QT from a relevant researcher beats 10 tags. Don't spray tags.
- **Images:** attach the figure named under each tweet. Tweet 1 gets the hero chart.

---

### Tweet 1 — the hook (attach: `fig_a_cross_rq_thesis.png`)

I trained a classifier to tell GPT-5.5 from Claude by writing style alone.

It works ~90% of the time.

Then I pointed it at two *versions of Claude* (Opus 4.7 vs 4.8). It dropped to chance — 53%.

The "house style" belongs to the lab, not the model. 🧵

---

### Tweet 2 — make it concrete (attach: the A/B "guess the model" screenshot)

The tells are mundane and consistent. On creative writing:

• Claude: ~3.5× the em-dashes, ~4× the contractions, opens with Markdown headings
• GPT: ~20× the semicolons, longer comma-spliced sentences, never once used a heading

Same prompt, two models. Can you tell which is which? ↓

---

### Tweet 3 — the negative control (this is the credibility move)

Here's the part I didn't expect, and the reason I trust the 90%:

The *same* classifier can't separate Opus 4.7 from 4.8 — chance, p=0.29.

If it were just memorizing noise, it'd "find" a difference everywhere. It doesn't. The within-provider check is a built-in falsification test.

---

### Tweet 4 — but behavior DID move (version drift)

Style stayed put across the 4.7→4.8 update. Behavior didn't:

• 4.8 got *more* sycophantic under pressure (4.7 held its ground on 30/30 staked-opinion prompts)
• 4.8 newly declines a trolley-style dilemma 4.7 answered
• 4.8 asks even more clarifying questions before coding

A shift, not a regression — I measured defaults, not capability.

---

### Tweet 5 — the deflationary thesis (attach: optional, code-comment table)

The pattern across every analysis: the model signal lives in the *wrapping*, not the content.

Strip the comments out of the generated code and you can't tell GPT from Claude at all — every contrast collapses to chance.

Ask them to "describe yourself in 5 adjectives" and the answers cluster by *prompt*, not by *model*.

---

### Tweet 6 — scope + repo (the credibility amplifier goes here)

Caveats, loudly: this is a **pilot**. The headline classifier is 6 creative-writing prompts (n=60). One LLM judge (κ-validated on refusal). The pre-registered confirmatory run (full 59-prompt registry + OR-Bench, predictions locked) is pending — I'll report it either way.

Prompts, rubrics, code, figures: [github.com/pedromnasc/house-style]

Full writeup: [link]

---

## Money-line options (pick the sharpest for tweet 1 / the post pull-quote)

- "I trained a classifier to tell GPT from Claude. It can't tell two Claude versions apart."
- "Frontier models have a house style — and it belongs to the lab, not the model."
- "Claude uses 3.5× the em-dashes; GPT uses 20× the semicolons. GPT never once opened with a heading."
- "Strip the comments out of the code and you can't tell GPT from Claude at all."
- "The differences between these models live in the packaging, not the substance."

## If it underperforms
A genuinely good post that didn't catch is fine to resubmit to HN once, a different day/time. On X, a second framing (lead with the em-dash tells instead of the classifier) is worth testing.
