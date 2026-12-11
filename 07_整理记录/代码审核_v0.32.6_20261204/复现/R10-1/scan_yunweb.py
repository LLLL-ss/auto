"""Static scan of yunweb.exe (not executed): look for auth / bind-address strings."""
import re, sys
path = sys.argv[1]
data = open(path, 'rb').read()
print('size', len(data))
pats = [b'USR', b'PWD', b'Authorization', b'WWW-Authenticate', b'401', b'Basic', b'AutoID', b'atreturn', b'autoindex', b'0.0.0.0', b'127.0.0.1', b'IPV6', b'PORT', b'bind', b'listen']
for p in pats:
    hits = [m.start() for m in re.finditer(re.escape(p), data)]
    print(p.decode(), len(hits))
    for h in hits[:3]:
        ctx = data[max(0, h-40):h+60]
        print('   ', re.sub(rb'[^\x20-\x7e]', b'.', ctx).decode())
