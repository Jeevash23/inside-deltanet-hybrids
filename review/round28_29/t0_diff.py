"""Review test 0. Is the wrapper / capture / batch code of r28_transplant.py the same text as in r29_common.py, apart from known differences?"""
import re, difflib
HERE = "."
a = open(f"{HERE}/src/r28_transplant.py").read().split("\n"); b = open(f"{HERE}/src/r29_common.py").read().split("\n")
norm = lambda L: [re.sub(r"\s+", " ", x.split("   #")[0]).strip() for x in L]
A = norm(a[15:27] + a[52:81]); B = norm(b)
B = [x for x in B if x]
for line in A:
    if line and line not in B:
        close = difflib.get_close_matches(line, B, n=1, cutoff=0.5)
        print("r28 :", line); print("r29c:", close[0] if close else "(no close line)"); print()
