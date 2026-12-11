import io
p = "sheet.py"
s = io.open(p, encoding="utf-8", newline="").read().replace("\r\n", "\n")
pairs = [
    ('''            for (status, reason), count in groups.most_common(14):
                print(f"   {count:6d} {status}:{reason}")
''', '''            for index, ((status, reason), count) in enumerate(groups.most_common(16)):
                print(f"   #{index:<2d} {count:6d} {status}:{reason}")
'''),
    ('''        pool = [r["frame"] for r in rows if r["frame"] >= args.skip and matches(r, args.category)]
''', '''        category = args.category
        if category.startswith("#"):       # index printed by --list (command lines cannot carry the Chinese reason)
            groups = Counter((r["road"]["status"], r["road"]["reason"].split("；")[0][:22]) for r in rows)
            status, reason = groups.most_common(16)[int(category[1:])][0]
            pool = [r["frame"] for r in rows if r["frame"] >= args.skip and r["road"]["status"] == status
                    and r["road"]["reason"].split("；")[0][:22] == reason]
            print("group", status, reason)
        else:
            pool = [r["frame"] for r in rows if r["frame"] >= args.skip and matches(r, category)]
'''),
]
for old, new in pairs:
    assert s.count(old) == 1, old
    s = s.replace(old, new)
io.open(p, "w", encoding="utf-8", newline="").write(s)
print("ok")
