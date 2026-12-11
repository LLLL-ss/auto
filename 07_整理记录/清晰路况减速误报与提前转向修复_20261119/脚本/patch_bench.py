import io
p = "backend_bench.py"
s = io.open(p, encoding="utf-8", newline="").read()
nl = "\r\n" if "\r\n" in s else "\n"
s = s.replace("\r\n", "\n")
start = s.index("    def put(self, name, value):")
stop = s.index("def build(app: Path, video: Path):")
new = '''    def put(self, name, value):
        """Store a private copy (later stages mutate what they receive) and pass the original on."""
        self.calls.append((name, pickle.dumps(value, protocol=pickle.HIGHEST_PROTOCOL)))
        return value

    def get(self, name):
        if self.cursor >= len(self.calls) or self.calls[self.cursor][0] != name:
            have = self.calls[self.cursor][0] if self.cursor < len(self.calls) else "nothing"
            raise RuntimeError(f"frame {self.frame}: replay asked for {name} but the recording has {have}: "
                               "the code under test requests the networks differently")
        value = pickle.loads(self.calls[self.cursor][1])
        self.cursor += 1
        return value


class DepthHandle:
    def __init__(self, array):
        self.array = array

    def cpu(self):
        return self

    def numpy(self):
        return self.array


def install(pipe, tape):
    """Route every network call through the tape."""
    record = tape.record
    detect, segment = pipe._front_detect, pipe._front_segment
    pipe._front_detect = (lambda img, t: tape.put("detect", detect(img, t))) if record else (lambda img, t: tape.get("detect"))
    pipe._front_segment = ((lambda img, obstacles: tape.put("segment", segment(img, obstacles))) if record
                           else (lambda img, obstacles: tape.get("segment")))
    refiner = pipe.refiner
    if refiner is not None:
        collect = refiner.collect
        if record:
            refiner.collect = lambda handle: tape.put("refine", collect(handle))
        else:
            refiner.submit = lambda img: None
            refiner.collect = lambda handle: tape.get("refine")
    specialist = getattr(pipe, "turn_specialist", None)
    if specialist is not None:
        predict, context = specialist.predict, specialist.surface_context
        if record:
            specialist.predict = lambda img: tape.put("specialist", predict(img))
            specialist.surface_context = lambda: tape.put("specialist_surface", context())
        else:
            specialist.predict = lambda img: tape.get("specialist")
            specialist.surface_context = lambda: tape.get("specialist_surface")
    depth = getattr(pipe, "metric_depth", None)
    if depth is not None:
        depth_submit = depth.submit
        if record:
            depth.submit = lambda img, fx: DepthHandle(tape.put("depth", depth_submit(img, fx).cpu().numpy()))
        else:
            depth.submit = lambda img, fx: DepthHandle(tape.get("depth"))


'''
s = s[:start] + new + s[stop:]
old = '''    elif hasattr(value, "__dict__"):
        h.update(type(value).__name__.encode())
        feed(h, {k: v for k, v in vars(value).items() if not k.startswith("_")}, depth + 1)
    else:
        h.update(repr(value).encode("utf-8"))
'''
assert s.count(old) == 1
s = s.replace(old, '''    elif callable(value):
        h.update(getattr(value, "__qualname__", type(value).__name__).encode())
    elif hasattr(value, "__dict__"):
        h.update(type(value).__name__.encode())
        feed(h, {k: v for k, v in vars(value).items() if not k.startswith("_")}, depth + 1)
    elif hasattr(value, "__iter__"):
        feed(h, list(value), depth + 1)
    else:
        text = repr(value)
        h.update((type(value).__name__ if " at 0x" in text else text).encode("utf-8"))
''')
io.open(p, "w", encoding="utf-8", newline="").write(s.replace("\n", nl))
print("ok")
