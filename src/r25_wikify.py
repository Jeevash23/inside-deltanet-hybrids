"""Put ordinary prose into wikitext-103's formatting: a space before punctuation, intra-word hyphens as ' @-@ '."""
import re
def wikify(s):
    s = re.sub(r"(?<=\w)-(?=\w)", " @-@ ", s)
    s = re.sub(r"(?<=\S)([,.;:!?])", r" \1", s)          # space before punctuation
    s = re.sub(r"(’s|'s)\b", r" 's", s)
    return re.sub(r"  +", " ", s)
