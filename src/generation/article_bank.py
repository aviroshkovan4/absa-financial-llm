"""Self-authored financial article generator (LLM #1, offline).

The article language in this module is authored by the model (Claude) directly:
a large library of financial sentences spanning every aspect and sentiment level,
plus five distinct house styles. A deterministic assembler samples a correlated
latent sentiment profile, selects sentiment-appropriate sentences for each
aspect, and composes a varied article. The label for each aspect is the latent
score that produced its sentences, so labels faithfully match the prose.

This is *templated assembly of model-authored text*, not one independent LLM
sample per article (see DATA_CARD.md). It runs offline at zero API cost and the
combinatorial space (sentence variants x numeric ranges x ordering x styles x
companies) yields millions of distinct articles, so 7,000 unique samples are
easily produced.
"""
from __future__ import annotations

import random

from src.common.constants import ASPECTS

# --------------------------------------------------------------------------- #
# Company / context vocabulary
# --------------------------------------------------------------------------- #
_PREFIX = ["Atlas", "Vertex", "Nimbus", "Quanta", "Helix", "Orion", "Sable",
           "Meridian", "Cobalt", "Lumen", "Crestline", "Granite", "Pioneer",
           "Northwind", "Sterling", "Beacon", "Halcyon", "Ironwood", "Solstice",
           "Vanguard", "Cardinal", "Summit", "Aurora", "Tempest", "Keystone"]
_SUFFIX = ["Dynamics", "Technologies", "Industries", "Holdings", "Systems",
           "Labs", "Capital", "Networks", "Materials", "Therapeutics",
           "Logistics", "Semiconductor", "Energy", "Financial", "Robotics",
           "Bioscience", "Software", "Group", "Partners", "Corporation"]
_SECTOR = ["industrial automation", "cloud software", "semiconductors",
           "specialty chemicals", "medical devices", "renewable energy",
           "consumer electronics", "biotechnology", "logistics and freight",
           "financial services", "aerospace components", "electric mobility",
           "data infrastructure", "precision manufacturing", "cybersecurity"]
_REGION = ["North America", "EMEA", "the Asia-Pacific region", "Latin America",
           "its domestic market", "international markets"]
_QUARTER = ["Q1", "Q2", "Q3", "Q4"]


def _company(rng: random.Random) -> dict:
    name = f"{rng.choice(_PREFIX)} {rng.choice(_SUFFIX)}"
    ticker = "".join(w[0] for w in name.split())[:4].upper()
    year = rng.choice([2023, 2024, 2025])
    return {
        "company": name,
        "ticker": ticker,
        "sector": rng.choice(_SECTOR),
        "region": rng.choice(_REGION),
        "q": f"{rng.choice(_QUARTER)} FY{year}",
        "peer": f"{rng.choice(_PREFIX)} {rng.choice(_SUFFIX)}",
    }


# --------------------------------------------------------------------------- #
# Numeric helpers (magnitude scales with sentiment intensity)
# --------------------------------------------------------------------------- #
def _pct(rng: random.Random, intensity: float) -> str:
    val = 1.5 + intensity * 33 + rng.uniform(-1.2, 1.2)
    return f"{max(0.3, val):.1f}%"


def _amt(rng: random.Random) -> str:
    scale = rng.choice(["million", "billion"])
    base = rng.uniform(120, 950) if scale == "million" else rng.uniform(1.1, 18.0)
    return f"${base:.1f} {scale}"


def _bps(rng: random.Random, intensity: float) -> str:
    return f"{int(20 + intensity * 380 + rng.uniform(-10, 10))} basis points"


def _money_per_share(rng: random.Random) -> str:
    return f"${rng.uniform(0.2, 4.5):.2f}"


def _fill(template: str, ctx: dict, rng: random.Random, intensity: float) -> str:
    """Render a sentence template, filling numeric + context placeholders."""
    out = template
    repl = {
        "{company}": ctx["company"], "{ticker}": ctx["ticker"],
        "{sector}": ctx["sector"], "{region}": ctx["region"],
        "{q}": ctx["q"], "{peer}": ctx["peer"],
    }
    for k, v in repl.items():
        out = out.replace(k, v)
    # Numeric placeholders are sampled afresh each render for variety.
    while "{pct}" in out:
        out = out.replace("{pct}", _pct(rng, intensity), 1)
    while "{amt}" in out:
        out = out.replace("{amt}", _amt(rng), 1)
    while "{bps}" in out:
        out = out.replace("{bps}", _bps(rng, intensity), 1)
    while "{eps}" in out:
        out = out.replace("{eps}", _money_per_share(rng), 1)
    return out


# --------------------------------------------------------------------------- #
# Sentiment buckets
# --------------------------------------------------------------------------- #
# index 0..4 -> very negative .. very positive
def _bucket(score: float) -> int:
    if score < -0.6:
        return 0
    if score < -0.2:
        return 1
    if score < 0.2:
        return 2
    if score < 0.6:
        return 3
    return 4


# --------------------------------------------------------------------------- #
# Aspect sentence banks (author: Claude). [bucket][variant]
# Buckets: 0 very-neg, 1 neg, 2 neutral/mixed, 3 pos, 4 very-pos
# --------------------------------------------------------------------------- #
REVENUE = [
    [  # very negative
        "Revenue collapsed to {amt} in {q}, down {pct} year over year and well short of guidance.",
        "Top-line sales fell sharply by {pct}, with {amt} in revenue missing even the most bearish estimates.",
        "{company} reported a steep {pct} decline in revenue to {amt}, as demand evaporated across {region}.",
        "Sales contracted {pct} to {amt}, the worst quarterly print in the company's recent history.",
    ],
    [  # negative
        "Revenue slipped {pct} to {amt}, falling modestly below consensus.",
        "Top-line growth turned negative this quarter, with sales of {amt} down {pct} on soft demand in {region}.",
        "{company} posted revenue of {amt}, a {pct} decline that disappointed analysts.",
        "Sales eased {pct} to {amt} as pricing pressure offset volume gains.",
    ],
    [  # neutral / mixed
        "Revenue was broadly flat at {amt}, roughly in line with the prior-year quarter.",
        "{company} reported {amt} in revenue, little changed and largely matching expectations.",
        "Top-line results were mixed, with {amt} in sales as strength in {region} offset weakness elsewhere.",
        "Revenue held steady near {amt}, neither beating nor missing the Street in any meaningful way.",
    ],
    [  # positive
        "Revenue rose {pct} to {amt}, comfortably ahead of consensus.",
        "{company} grew top-line sales {pct} to {amt}, with healthy demand across {region}.",
        "Revenue advanced {pct} to {amt}, beating estimates on stronger volumes.",
        "Sales climbed {pct} to {amt}, marking another quarter of above-market growth.",
    ],
    [  # very positive
        "Revenue surged {pct} to a record {amt}, blowing past every analyst estimate.",
        "{company} delivered blockbuster sales of {amt}, up {pct} year over year and an all-time high.",
        "Top-line revenue rocketed {pct} to {amt}, the strongest quarter the company has ever reported.",
        "Sales soared {pct} to a record {amt}, driven by broad-based demand across {region}.",
    ],
]

GROWTH = [
    [
        "Underlying growth has stalled completely, with new-customer additions turning negative for the first time.",
        "The growth story appears broken: backlog shrank and bookings fell {pct} sequentially.",
        "Momentum has reversed, as {company} guided to further volume declines in {region}.",
    ],
    [
        "Growth decelerated noticeably, with bookings up only marginally and the pipeline thinning.",
        "Forward momentum softened, as new-logo additions slowed and demand in {region} cooled.",
        "The growth trajectory flattened, with management conceding that expansion has become harder to come by.",
    ],
    [
        "Growth was steady but unspectacular, tracking roughly in line with the broader market.",
        "Expansion continued at a moderate pace, with bookings up a modest {pct}.",
        "The growth profile looked stable, neither accelerating nor decelerating versus last quarter.",
    ],
    [
        "Growth remained robust, with bookings up {pct} and the customer pipeline expanding across {region}.",
        "{company} sustained strong momentum, adding new logos at an accelerating clip.",
        "Expansion stayed healthy, as recurring revenue grew {pct} and retention improved.",
    ],
    [
        "Growth is firing on all cylinders, with bookings up {pct} and a record pipeline heading into next year.",
        "Momentum is exceptional: {company} is compounding at {pct} with no sign of saturation in {region}.",
        "The growth engine accelerated dramatically, with new-customer additions hitting an all-time high.",
    ],
]

PROFITABILITY = [
    [
        "Margins cratered as costs spiraled, pushing the company to an operating loss of {amt}.",
        "Profitability deteriorated badly, with gross margin contracting {bps} and the firm slipping into the red.",
        "Earnings quality was poor: margins compressed {bps} and free cash flow turned sharply negative.",
    ],
    [
        "Margins narrowed {bps} as input costs outpaced pricing, pressuring earnings.",
        "Profitability slipped, with operating margin down {bps} and EPS of {eps} below plan.",
        "Cost inflation weighed on the bottom line, trimming gross margin by {bps}.",
    ],
    [
        "Margins were stable, holding roughly flat as cost control offset modest pricing headwinds.",
        "Profitability was unremarkable, with operating margin little changed and EPS of {eps} in line.",
        "Earnings held steady, with margins broadly flat versus the prior year.",
    ],
    [
        "Margins expanded {bps} on disciplined cost management, lifting EPS to {eps}.",
        "Profitability improved, with operating margin up {bps} and earnings ahead of expectations.",
        "Gross margin widened {bps} as operating leverage kicked in, boosting EPS to {eps}.",
    ],
    [
        "Margins hit a record, expanding {bps} as operating leverage drove EPS to {eps}, far above consensus.",
        "Profitability was outstanding, with gross margin up {bps} and free cash flow at an all-time high.",
        "The company posted exceptional earnings quality, with margins surging {bps} and EPS of {eps}.",
    ],
]

MANAGEMENT = [
    [
        "Management's credibility is in question after a third consecutive guidance miss and an abrupt CFO departure.",
        "The leadership team appeared rattled on the call, offering few convincing answers on execution.",
        "Investors have lost confidence in management, whose strategy has repeatedly failed to deliver.",
    ],
    [
        "Management's execution looked shaky, and the strategic messaging was muddled.",
        "The leadership team struck a defensive tone, acknowledging missteps in {region}.",
        "Questions linger about management's ability to execute the turnaround it has promised.",
    ],
    [
        "Management offered a measured, business-as-usual update with no major strategic shifts.",
        "The leadership team came across as competent if unremarkable, reiterating existing priorities.",
        "Management's commentary was steady, neither inspiring nor concerning.",
    ],
    [
        "Management executed well, delivering on prior commitments and articulating a clear strategy.",
        "The leadership team inspired confidence, with crisp answers and a credible capital-allocation plan.",
        "Management demonstrated strong execution, building on a solid track record in {region}.",
    ],
    [
        "Management was exceptional, executing flawlessly and laying out a visionary, well-capitalized strategy.",
        "The leadership team earned widespread praise for disciplined execution and transparent communication.",
        "Investors lauded management, whose track record and bold roadmap inspire real confidence.",
    ],
]

GUIDANCE = [
    [
        "The company slashed full-year guidance, now expecting revenue {pct} below prior targets.",
        "Management withdrew its outlook entirely, citing a lack of visibility into demand trends in {region}.",
        "Forward guidance was cut sharply, with the firm warning of continued pressure into next year.",
    ],
    [
        "Guidance was trimmed modestly, with management nudging full-year targets lower.",
        "The outlook softened, as the company guided to the low end of its prior range.",
        "Management tempered expectations, flagging a more cautious second half.",
    ],
    [
        "Guidance was reaffirmed, with management holding full-year targets unchanged.",
        "The outlook was steady, as the company maintained its prior revenue range.",
        "Management kept guidance intact, signaling neither optimism nor caution beyond the norm.",
    ],
    [
        "Management raised full-year guidance, citing stronger demand and a healthy pipeline.",
        "The outlook brightened, with the company lifting its revenue target by {pct}.",
        "Guidance moved higher, as management expressed growing confidence in {region}.",
    ],
    [
        "Management sharply raised guidance, now targeting revenue {pct} above prior expectations.",
        "The outlook was exceptionally bullish, with the company guiding well ahead of consensus.",
        "Guidance was lifted dramatically, reflecting record demand and an expanding pipeline.",
    ],
]

RISK = [
    [  # very negative risk picture (score near -1: risk is high/concerning)
        "Risks are mounting alarmingly: a covenant breach looms, litigation is escalating, and liquidity is thin.",
        "The balance sheet looks precarious, with rising debt, an SEC inquiry, and intensifying competition.",
        "Downside risks dominate, from a deteriorating macro backdrop to a possible covenant default.",
    ],
    [
        "Several risks bear watching, including elevated leverage and softening conditions in {region}.",
        "The risk profile worsened, with competitive pressure and a heavier debt load.",
        "Management flagged growing macro and regulatory risks that could weigh on results.",
    ],
    [
        "The risk picture is balanced, with manageable leverage and the usual cyclical exposures.",
        "Risks appear contained, with a stable balance sheet and no major new red flags.",
        "Management characterized risks as routine, citing typical competitive and macro factors.",
    ],
    [
        "The risk profile is favorable, supported by low leverage and strong free cash flow.",
        "Downside risks look well contained, with a healthy balance sheet and diversified demand.",
        "Management has de-risked the business, reducing debt and hedging key exposures in {region}.",
    ],
    [
        "Risk is exceptionally low: the company is net-cash, litigation-free, and insulated from macro shocks.",
        "The balance sheet is fortress-like, with ample liquidity and virtually no refinancing risk.",
        "Downside risks are minimal, underpinned by a pristine balance sheet and durable competitive moats.",
    ],
]

_BANKS = {
    "revenue": REVENUE, "growth": GROWTH, "profitability": PROFITABILITY,
    "management": MANAGEMENT, "guidance": GUIDANCE, "risk": RISK,
}

# --------------------------------------------------------------------------- #
# Style scaffolding (author: Claude)
# --------------------------------------------------------------------------- #
_HEADLINES = {
    "earnings_report": "{company} ({ticker}) {q} Earnings Report",
    "analyst_report": "{company} ({ticker}): Initiating Coverage — {q} Review",
    "press_release": "FOR IMMEDIATE RELEASE — {company} Announces {q} Results",
    "financial_news": "{company} shares in focus after {q} results",
    "investor_commentary": "My take on {company} ({ticker}) after {q}",
}

_OPENERS = {
    "earnings_report": [
        "{company} ({ticker}), a leader in {sector}, today reported financial results for {q}.",
        "{company} today announced operating results for {q}, reflecting performance across {region}.",
    ],
    "analyst_report": [
        "We review {company} ({ticker}) following its {q} print and update our thesis on the {sector} name.",
        "Following {q} results, we revisit our outlook on {company}, a {sector} operator with exposure to {region}.",
    ],
    "press_release": [
        "{company} ({ticker}) today announced results for {q}, highlighting developments across its {sector} business.",
        "{company} is pleased to report {q} results, underscoring its position in {sector}.",
    ],
    "financial_news": [
        "Shares of {company} ({ticker}) drew attention this week after the {sector} firm posted {q} results.",
        "{company}, a {sector} player, reported {q} earnings that gave investors plenty to digest.",
    ],
    "investor_commentary": [
        "I've been watching {company} ({ticker}) closely, and its {q} results crystallized my view on the {sector} name.",
        "After digging into {company}'s {q} numbers, here's how I'm thinking about this {sector} stock.",
    ],
}

_CLOSERS = {
    "earnings_report": [
        "A conference call to discuss {q} results will follow.",
        "Detailed financial statements are available in the company's quarterly filing.",
    ],
    "analyst_report": [
        "We will revisit our rating and price target after monitoring execution into next quarter.",
        "On balance, the risk/reward keeps us watchful as the {sector} cycle evolves.",
    ],
    "press_release": [
        "Management will host a webcast to review the quarter in detail.",
        "Forward-looking statements are subject to the risks described in the company's filings.",
    ],
    "financial_news": [
        "Investors will be watching closely to see whether the trends hold next quarter.",
        "The market reaction underscored how much is riding on the company's execution.",
    ],
    "investor_commentary": [
        "For now, I'm sizing my position to match my conviction — and watching the next print closely.",
        "I'll be revisiting the thesis as the story develops over the coming quarters.",
    ],
}

_CONNECTORS = ["", "Meanwhile, ", "On the operational side, ", "Notably, ",
               "Elsewhere, ", "Importantly, ", "At the same time, "]


def _aspect_sentence(aspect: str, score: float, ctx: dict, rng: random.Random) -> str:
    bucket = _bucket(score)
    template = rng.choice(_BANKS[aspect][bucket])
    return _fill(template, ctx, rng, abs(score))


def _decap(sentence: str, ctx: dict) -> str:
    """Lowercase the first letter when a sentence follows a connector, unless it
    begins with a proper noun (company name) or the pronoun 'I'."""
    if not sentence:
        return sentence
    if sentence.startswith(ctx["company"]) or sentence.startswith("I "):
        return sentence
    return sentence[0].lower() + sentence[1:]


def _with_connector(sentence: str, connector: str, ctx: dict) -> str:
    if not connector:
        return sentence
    return connector + _decap(sentence, ctx)


def compose_article(profile: dict[str, float], style: str, rng: random.Random) -> str:
    """Compose one article in ``style`` consistent with the score ``profile``."""
    ctx = _company(rng)
    opener = _fill(rng.choice(_OPENERS[style]), ctx, rng, 0.5)

    # One sentence per aspect; order shuffled for variety, revenue tends first.
    order = ASPECTS.copy()
    rng.shuffle(order)
    if "revenue" in order:
        order.remove("revenue")
        order.insert(0, "revenue")

    body_parts = []
    for i, aspect in enumerate(order):
        sent = _aspect_sentence(aspect, profile[aspect], ctx, rng)
        connector = "" if i == 0 else rng.choice(_CONNECTORS)
        body_parts.append(_with_connector(sent, connector, ctx))

    # Add several extra aspect sentences to reach a fuller article length
    # (~180-260 words). Each extra stays consistent with its aspect's score.
    n_extra = rng.choice([3, 4, 4, 5])
    used_variants: set[str] = set(body_parts)
    for _ in range(n_extra):
        extra_aspect = rng.choice(ASPECTS)
        extra = _aspect_sentence(extra_aspect, profile[extra_aspect], ctx, rng)
        if extra in used_variants:  # avoid duplicating an exact sentence
            continue
        used_variants.add(extra)
        pos = rng.randint(1, len(body_parts))
        body_parts.insert(pos, _with_connector(extra, rng.choice(_CONNECTORS), ctx))

    closer = _fill(rng.choice(_CLOSERS[style]), ctx, rng, 0.5)
    article = " ".join([opener] + body_parts + [closer])
    return article
