"""Zero-shot prompts for the knowledge experts. Score = next-token p(Yes) vs p(No), renormalised over the two.
Each entry: (template, uses_image, token that means FAKE). p_fake = p(Yes) if the fake token is 'Yes', else p(No)."""

POST = ('Here is a social media / news post with its image.\n'
        'Title: "{t}"\n'
        'Using the image and your knowledge of the world, is this post fake, false or misleading? '
        'Answer with only Yes or No.')
CLAIM = ('Claim: "{t}"\nBased on scientific and medical facts and your knowledge of the world, '
         'is this claim true? Answer with only Yes or No.')
CLAIM_F = ('Claim: "{t}"\nBased on scientific and medical facts and your knowledge of the world, '
           'is this claim false or misleading? Answer with only Yes or No.')
FACTCHK = ('You are a professional fact-checker. Look at the image and this claim: "{t}"\n'
           'Would you rate this claim as true? Answer with only Yes or No.')
IMGSUP = ('Text: "{t}"\nDoes the image genuinely show or support what the text says, without being '
          'miscaptioned or taken out of context? Answer with only Yes or No.')
TFACT = ('You are a professional fact-checker. A post makes this claim: "{t}"\n'
         'Would you rate it True or Mostly True (not false, misleading, satire or miscaptioned)? Answer with only Yes or No.')

# Vision-language model (Qwen2.5-VL) prompts. The negated ones (claim_false*) are the "negation / yes-bias" probes.
VL_PROMPTS = {
    'post_fake': (POST, True, 'Yes'),
    'claim_true': (CLAIM, True, 'No'),
    'claim_text': (CLAIM, False, 'No'),
    'claim_false': (CLAIM_F, True, 'Yes'),
    'claim_false_text': (CLAIM_F, False, 'Yes'),
    'factcheck': (FACTCHK, True, 'No'),
    'img_support': (IMGSUP, True, 'No'),
}
# Text-only LLM (Qwen2.5-7B/14B/32B-Instruct) prompts; p_fake = p(No) for both.
TEXT_PROMPTS = {'claim': CLAIM, 'fact': TFACT}
