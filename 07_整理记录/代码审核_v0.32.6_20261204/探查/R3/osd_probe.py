import sys; sys.path.insert(0, sys.argv[1])
from ruralav.osd import parse_speed_candidates
for s in ['29RM/H','1lKM/H','2LKM/H','3GKM/H','4DKM/H','S9KM/H','s9km/h','oKM/H','29 RM/H','12H','B KM/H']:
    print(repr(s), parse_speed_candidates(s))
