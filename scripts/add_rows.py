import csv, sys, os, json
# usage: add_rows.py <page> <json-file>  ; json = list of [track_path,title,posted,plays,likes,reposts,comments,genre]
page, jf = sys.argv[1], sys.argv[2]
out = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "raw", f"tracks_{page}.csv")
rows = json.load(open(jf))
existing = set()
if os.path.exists(out):
    with open(out, newline='') as f:
        for r in csv.DictReader(f): existing.add(r['track_path'])
new = not os.path.exists(out)
n = 0
with open(out, 'a', newline='') as f:
    w = csv.writer(f)
    if new: w.writerow(['page','track_path','title','posted','plays','likes','reposts','comments','genre'])
    for r in rows:
        if r[0] in existing: continue
        existing.add(r[0])
        clean = [str(x).replace(',','') if i in (3,4,5,6) else x for i,x in enumerate(r)]
        w.writerow([page]+clean); n += 1
print("added", n, "total", len(existing))
