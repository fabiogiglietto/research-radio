"""
Claude Script Generator - writes the two-host podcast dialogue script.

Replaces Gemini for script generation; Gemini is kept only for TTS. The output
format contract is unchanged: plain-text lines prefixed "Host:" / "Cohost:",
which GeminiAudioGenerator.generate_audio() consumes directly for multi-speaker
synthesis.
"""

import random
import time
from typing import Optional

import anthropic

from config import (
    SHOW_FIELD,
    SHOW_NAME,
    SHOW_NAME_SPOKEN,
    SHOW_PRONUNCIATION,
    SHOW_PRONUNCIATION_REMINDER,
    SHOW_TOPICS_LONG,
)

# HTTP statuses worth retrying (rate limit, overload, transient server errors).
_RETRYABLE_STATUS = {429, 500, 502, 503, 504, 529}

# fg-zettelkasten summary fields used to scaffold the discussion (in order).
_SUMMARY_FIELDS = ("key_claims", "contributions", "methods", "findings", "framing")


def _format_summary(summary: dict) -> str:
    """Render an fg-zettelkasten structured summary as a prompt scaffold."""
    lines = []
    for field in _SUMMARY_FIELDS:
        value = summary.get(field)
        if not value:
            continue
        if isinstance(value, list):
            value = "; ".join(str(v) for v in value)
        lines.append(f"{field.replace('_', ' ').title()}: {value}")
    return "\n".join(lines)


_RELATIONSHIP_GLOSS = {
    "extends": "builds on / generalises",
    "tension": "disagrees with / complicates",
    "shared-method": "uses the same method, applied differently",
    "shared-context": "same population, platform or event",
    "precursor": "set up the problem this paper takes on",
    "application": "puts that paper's idea to work",
}


def _format_connections(related: list) -> str:
    """Render the connections brief as a prompt block.

    Everything the hosts are permitted to say about an earlier paper is in
    here — deliberately, so there is a fixed substrate to speak from rather
    than a gist to embellish from.
    """
    blocks = []
    for item in related:
        gloss = _RELATIONSHIP_GLOSS.get(item.get("relationship"), item.get("relationship", ""))
        lines = [
            f"- {item['spoken_reference']} — say the name this way, out loud.",
            f"  Their paper: {item['title']}",
            f"  Our episode on it: \"{item['episode_title']}\" ({item['episode_pub_date']})",
            f"  Relationship: {gloss}",
            f"  What to say the link is: {item['claim']}",
        ]
        if item.get("anchor_new"):
            lines.append(f"  Grounded in this paper's claim: {item['anchor_new']}")
        lines.append(f"  Grounded in their claim: {item['anchor_related']}")
        blocks.append("\n".join(lines))
    return "\n".join(blocks)


class ClaudeScriptGenerator:
    """Generates podcast scripts and episode titles with the Claude API."""

    MAX_RETRIES = 3
    RETRY_BASE_DELAY = 2  # seconds

    # Send calls through the Message Batches API, at half price, and wait this
    # long for each before making the ordinary call instead. 0 means never.
    # A batch that times out turns batching off for the rest of the run, so a
    # slow day costs one wait. Set by src/main.py and regenerate_episode.py.
    batch_wait_seconds = 0
    BATCH_POLL_SECONDS = 30

    # Set when the account's spending limit stopped a call: every later call
    # will fail too, whatever the paper.
    limit_reached = False

    def __init__(self, api_key: Optional[str], model: str,
                 title_model: Optional[str] = None):
        """Initialize with the script model id and an optional Anthropic API key.

        Pass `api_key=None` (the CI path) to construct the SDK client zero-arg
        so it resolves whatever credential the environment provides — an API
        key, or a Workload Identity Federation token exchange. Passing an
        explicit api_key pins tier 1 of the SDK's credential chain, which
        "always overrides everything else" and would defeat federation.

        `title_model` (default: same as `model`) handles only the short
        episode-title call — a cheap model is fine there."""
        self.client = anthropic.Anthropic(api_key=api_key) if api_key \
            else anthropic.Anthropic()
        self.model = model
        self.title_model = title_model or model

    def _create_batched(self, **kwargs):
        """Run one request as a batch; its Message, or None if that did not work.

        The batch is awaited inside this run rather than picked up by a later
        one: most finish within an hour, and a run then leaves nothing behind.
        """
        batches = self.client.messages.batches
        batch = None
        try:
            batch = batches.create(requests=[{"custom_id": "call", "params": kwargs}])
            deadline = time.monotonic() + self.batch_wait_seconds
            while batch.processing_status != "ended":
                if time.monotonic() > deadline:
                    print(f"  Batch not done after {self.batch_wait_seconds}s")
                    self.batch_wait_seconds = 0
                    batches.cancel(batch.id)
                    return None
                time.sleep(self.BATCH_POLL_SECONDS)
                batch = batches.retrieve(batch.id)
            result = next(iter(batches.results(batch.id))).result
            if result.type == "succeeded":
                return result.message
            print(f"  Batch request {result.type}")
        except (anthropic.APIError, StopIteration) as e:
            print(f"  Batch failed: {e}")
        return None

    def _create(self, **kwargs):
        """One reply from Claude, by batch when enabled, else (or then) directly.

        The title call is always direct: it costs a fraction of a cent.
        """
        if self.batch_wait_seconds and kwargs.get("model") != self.title_model:
            message = self._create_batched(**kwargs)
            if message is not None:
                return message
            print("  Making the ordinary call instead")
        return self.client.messages.create(**kwargs)

    def _complete_with_retry(self, **kwargs) -> str:
        """Call messages.create with retry on transient API errors.

        Returns the concatenated text of the response, and raises RuntimeError
        when the reply was refused or cut off at max_tokens: half a script
        would otherwise become an episode without an ending. Uses the Anthropic
        SDK's typed exceptions (and their .status_code) rather than string
        matching.
        """
        for attempt in range(self.MAX_RETRIES):
            try:
                response = self._create(**kwargs)
                if response.stop_reason in ("refusal", "max_tokens"):
                    raise RuntimeError(
                        f"{kwargs.get('model')} stopped early ({response.stop_reason})")
                return "".join(
                    block.text
                    for block in response.content
                    if getattr(block, "type", None) == "text"
                )
            except anthropic.APIStatusError as e:
                if "usage limits" in str(e):
                    self.limit_reached = True
                retryable = e.status_code in _RETRYABLE_STATUS
                if retryable and attempt < self.MAX_RETRIES - 1:
                    delay = self.RETRY_BASE_DELAY * (2 ** attempt)
                    print(f"  Retrying in {delay}s (attempt {attempt + 1}/{self.MAX_RETRIES}): {e}")
                    time.sleep(delay)
                    continue
                raise
            except anthropic.APIConnectionError as e:
                if attempt < self.MAX_RETRIES - 1:
                    delay = self.RETRY_BASE_DELAY * (2 ** attempt)
                    print(f"  Retrying in {delay}s (attempt {attempt + 1}/{self.MAX_RETRIES}): {e}")
                    time.sleep(delay)
                    continue
                raise

    def complete(self, **kwargs) -> str:
        """Public entry to the retrying completion helper.

        `related_work` reuses this rather than constructing a second Anthropic
        client, so credential resolution and retry policy stay in one place.
        """
        return self._complete_with_retry(**kwargs)

    def generate_script(
        self,
        paper_text: str,
        paper_title: str,
        host_name: str = "Kore",
        cohost_name: str = "Charon",
        summary: Optional[dict] = None,
        *,
        related: Optional[list] = None,
    ) -> Optional[str]:
        """
        Generate a podcast conversation script from paper text.

        `summary`, when given, is the fg-zettelkasten structured summary; it
        scaffolds the discussion while the full paper text remains the source
        of fidelity.

        `related` is the connections brief from `related_work.select_related` —
        papers the show has already covered that speak to this one. It is
        keyword-only on purpose: callers pass the voice names positionally, so
        a new positional parameter here would silently shift them. Returns
        formatted dialogue like:
        Host: Welcome to Research Radio...
        Cohost: Great to be here...
        """
        # ~5% chance of including self-aware AI humor in this episode
        ai_humor_guideline = ""
        if random.random() < 0.05:
            ai_humor_guideline = "\n- Include one or two brief, self-aware jokes about being AI-generated hosts — e.g., a playful quip about mispronunciations, audio glitches, or the quirks of AI-generated podcasts. Keep it light, natural, and don't overdo it."

        # Optional scaffold: a structured summary from the fg-zettelkasten vault.
        scaffold = ""
        if summary:
            digest = _format_summary(summary)
            if digest:
                scaffold = (
                    "\nA structured summary of this paper, from the curated "
                    "research vault, is provided as a scaffold. Use it to shape "
                    "the arc of the discussion around the key claims, findings "
                    "and framing — but ground every specific detail (numbers, "
                    "methods, quotes) in the full paper content below.\n\n"
                    f"Structured summary:\n{digest}\n"
                )

        # Optional: papers the show has already covered that speak to this one.
        connections = ""
        connections_guidelines = ""
        if related:
            connections = (
                "\nThe show has covered some of these papers before, and the brief "
                "below is the ONLY thing you know about them. Weave these "
                "connections into the conversation.\n\n"
                f"Connections brief:\n{_format_connections(related)}\n"
            )
            connections_guidelines = (
                "\n- Work the connections from the brief into the discussion where "
                "each one naturally belongs — beside the method, the finding or the "
                "implication it bears on. Do NOT announce them as a segment, do not "
                "stack them together in one place, and do not save them all for the end"
                "\n- When you raise one, mention that the show covered that paper in "
                "an earlier episode, naming it only by the episode title and month "
                "given in the brief. Never invent or guess an episode number"
                "\n- Speak every reference the way the brief writes it (for example "
                "\"Thiele and colleagues, 2025\"). Never read out a bracketed code, a "
                "citation key or a DOI — this is audio, and the TTS will spell them out"
                "\n- Say nothing about an earlier paper beyond what its brief entry "
                "states. The grounded claims are the whole of what you may assert; if "
                "you want to say more, say less instead"
                "\n- Keep all of this connective material to roughly 180-250 words in "
                "total, inside the same overall length target — it should displace "
                "generic commentary, not extend the episode"
            )

        pronunciation = f"\n{SHOW_PRONUNCIATION}" if SHOW_PRONUNCIATION else ""
        reminder = f" {SHOW_PRONUNCIATION_REMINDER}" if SHOW_PRONUNCIATION_REMINDER else ""

        prompt = f"""You are a podcast script writer. Create an engaging episode of "{SHOW_NAME}".{pronunciation}
It is a podcast featuring deep dive discussions on recent academic papers in {SHOW_TOPICS_LONG}.

The conversation should be between two hosts:
- Host (named {host_name}): The main host who guides the discussion and provides context
- Cohost (named {cohost_name}): A co-host who offers analysis, asks probing questions, and adds perspective

Important: This is a discussion ABOUT the paper by two podcast hosts. They are NOT the authors
and should not pretend to be. They should refer to the authors in third person (e.g., "The
researchers found..." or "According to the authors...").

Guidelines:
- Start by welcoming listeners to the show, writing its name as "{SHOW_NAME_SPOKEN}"{reminder}, have the hosts briefly introduce themselves by name, then introduce the paper's topic and authors
- Mention the authors by name naturally in the conversation (e.g., "As Boyd argues..." or "The team led by Ferrara found...")
- Explain the key findings and methodology in accessible terms
- Have both hosts share insights and build on each other's points
- Discuss implications and significance for the field{connections_guidelines}
- End with takeaways for the audience
- At the very end, the host should remind listeners that if they want to read the full paper, they can find the complete reference in the episode description, and encourage them to subscribe on Spotify and Apple Podcasts
- Use natural, conversational language{ai_humor_guideline}
- Target length: 8-12 minutes of dialogue (roughly 1200-1800 words)
- Format each line exactly as "Host: [dialogue]" or "Cohost: [dialogue]"
{scaffold}{connections}
Paper Title: {paper_title}

Paper Content:
{paper_text[:60000]}

Generate the podcast script now:"""

        try:
            return self._complete_with_retry(
                model=self.model,
                # CLAUDE_SCRIPT_MODEL always thinks, and thinking counts
                # against max_tokens; 16000 leaves headroom so the script is
                # not truncated, and is still safe for a non-streaming call.
                max_tokens=16000,
                output_config={"effort": "medium"},
                messages=[{"role": "user", "content": prompt}],
            ).strip()
        except Exception as e:
            print(f"Error generating script: {e}")
            return None

    def generate_episode_title(self, script: str, paper_title: str) -> Optional[str]:
        """
        Generate a podcast-style episode title based on the transcript.

        Args:
            script: The generated podcast script/transcript
            paper_title: Original paper title (for context)

        Returns:
            A catchy, podcast-appropriate episode title
        """
        prompt = f"""You are a podcast producer for "{SHOW_NAME}", a podcast about {SHOW_FIELD}.

Based on the following podcast transcript, generate a compelling episode title that:
- Is catchy and engaging for podcast listeners
- Captures the main theme or most interesting finding discussed
- Is concise (ideally 5-10 words, maximum 15 words)
- Sounds like a podcast episode title, not an academic paper title
- Does NOT start with "{SHOW_NAME}:" (that prefix will be added separately)

Original paper title (for context): {paper_title}

Podcast transcript:
{script[:15000]}

Generate ONLY the episode title, nothing else. No quotes, no explanation, just the title itself."""

        try:
            title = self._complete_with_retry(
                model=self.title_model,
                # Haiku 5.5 thinks by default; a cap sized for the title alone
                # could be spent before any text is written.
                max_tokens=2000,
                output_config={"effort": "low"},
                messages=[{"role": "user", "content": prompt}],
            ).strip()
            # Strip quotes and a redundant show-name prefix the
            # model sometimes adds despite the instruction not to.
            title = title.strip('"\'')
            if title.lower().startswith(f"{SHOW_NAME.lower()}:"):
                title = title[len(SHOW_NAME) + 1:].strip()
            # Reject obviously broken titles (empty, truncated, or a dangling
            # subtitle colon) so the caller falls back to the paper title — a
            # correct full title beats a mangled catchy one.
            if not title or title.endswith(":") or len(title.split()) < 3:
                print(f"  Discarding malformed episode title: {title!r}")
                return None
            return title
        except Exception as e:
            print(f"Error generating episode title: {e}")
            return None
