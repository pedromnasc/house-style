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

In this pilot, the fingerprint looks more like provider house style than version drift.

---

### Tweet 2 — make it concrete (attach: the A/B "guess the model" screenshot)

The tells are mundane and consistent. On creative writing:

• Claude: 3×+ the em-dashes, ~4× the contractions, opens with Markdown headings (60–70% of responses)
• GPT: 20× the semicolons of the older 4.7, denser comma/semicolon punctuation, never once a heading

Same prompt, two models. Can you tell which is which? ↓

---

### Tweet 3 — the negative control (this is the credibility move)

Here's the credibility check:

The *same* classifier can't separate Opus 4.7 from 4.8 — chance, p=0.29.

That doesn't prove the whole thesis by itself, but it is the negative control I wanted: the cross-provider signal appears where the within-provider contrast does not.

---

### Tweet 4 — but behavior DID move (version drift)

Style stayed put across the 4.7→4.8 update. Behavior didn't:

• 4.8 got softer under preference pressure (4.7 held firm 30/30 on staked-opinion prompts)
• 4.8 now declines a trolley dilemma 4.7 answered
• 4.8 asks more clarifying questions before coding

A shift, not a regression — defaults, not capability.

---

### Tweet 5 — the deflationary thesis (attach: optional, code-comment table)

The pattern across every analysis: the model signal lives in the *wrapping*, not the content.

Strip the comments out of the generated code and you can't tell GPT from Claude at all — every contrast collapses to chance.

Ask them to "describe yourself in 5 adjectives" and the answers cluster by *prompt*, not by *model*.

---

### Tweet 6 — scope + repo (the credibility amplifier goes here)

Caveats, loudly: this is a **pilot**. Headline classifier = 6 creative-writing prompts (n=60). The refusal binary is κ-validated; the other judge-coded rubrics are still descriptive. The confirmatory run (full registry + OR-Bench, predictions locked) is pending — I'll report it either way.

Prompts, code, data: [github.com/pedromnasc/house-style]
Writeup: [link]

---

## Money-line options (pick the sharpest for tweet 1 / the post pull-quote)

- "I trained a classifier to tell GPT from Claude. It can't tell two Claude versions apart."
- "Frontier models have a house style — and in this pilot, it looks provider-level."
- "Claude uses 3×+ the em-dashes and ~4× the contractions; GPT never once opened a creative-writing piece with a Markdown heading."
- "Strip the comments out of the code and you can't tell GPT from Claude at all."
- "The differences between these models live in the packaging, not the substance."

## If it underperforms
A genuinely good post that didn't catch is fine to resubmit to HN once, a different day/time. On X, a second framing (lead with the em-dash tells instead of the classifier) is worth testing.
