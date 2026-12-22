"""Names the return addresses of a thespeed_engine crash line, from obj/engine.map: python crash_syms.py <log>"""
import bisect, os, re, sys
syms = []
for l in open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "obj", "engine.map")):
    m = re.match(r" 000\d:[0-9a-f]{8}\s+(\S+)\s+([0-9a-f]{16})", l)
    if m:
        syms.append((int(m[2], 16) - 0x140000000, m[1]))
syms.sort()
for l in open(sys.argv[1], errors="replace"):
    if "(stage" in l:
        print(l[:150].strip())
        for a in l.split(")", 1)[1].split():
            v = int(a, 16)
            i = bisect.bisect(syms, (v, "~")) - 1
            print(hex(v), syms[i][1][:110], hex(v - syms[i][0]))
