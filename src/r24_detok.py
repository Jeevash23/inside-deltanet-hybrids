"""Undo wikitext-103's tokenised formatting (spaces before punctuation, @-@ and so on) to get ordinary-looking prose."""
import re
def detok(s):
    s = s.replace(" @-@ ", "-").replace(" @,@ ", ",").replace(" @.@ ", ".")
    s = re.sub(r" ([,.;:!?%)\]])", r"\1", s); s = re.sub(r"([(\[$£]) ", r"\1", s)
    s = re.sub(r" (n't|'s|'re|'ve|'ll|'d|'m)\b", r"\1", s); s = s.replace("s ' ", "s' ")
    s = re.sub(r'" ([^"\n]*?) "', r'"\1"', s)                       # quotes: " text " -> "text"
    s = re.sub(r"(\d) ?– ?(\d)", r"\1–\2", s); s = re.sub(r" / ", "/", s)
    s = re.sub(r"\n ?(= )+(.*?)( =)+ ?\n", lambda m: "\n\n" + m.group(2).strip() + "\n\n", s)   # headings on their own line
    s = re.sub(r"^ ?(= )+(.*?)( =)+ ?\n", lambda m: m.group(2).strip() + "\n\n", s)
    s = re.sub(r" ?\n ?", "\n", s); s = re.sub(r"\n{3,}", "\n\n", s); s = re.sub(r"  +", " ", s)
    return s.strip()
