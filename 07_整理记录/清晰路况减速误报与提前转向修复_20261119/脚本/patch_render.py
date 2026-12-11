import io
p = "render.py"
s = io.open(p, encoding="utf-8", newline="").read()
pairs = [
    ('    a.add_argument("--layers", default="")', '    a.add_argument("--layers", default="")\n    a.add_argument("--plain", action="store_true")'),
    ('            image = renderer.draw(frame, result, layers or None)', '            image = renderer.draw(frame, result, layers or None)\n            plain = image.copy()'),
    ('            scale = args.width / image.shape[1]', '            if args.plain:\n                image = plain\n            scale = args.width / image.shape[1]'),
]
nl = "\r\n" if "\r\n" in s else "\n"
for old, new in pairs:
    assert s.count(old) == 1, old
    s = s.replace(old, new.replace("\n", nl))
io.open(p, "w", encoding="utf-8", newline="").write(s)
print("ok")
