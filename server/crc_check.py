"""CRC32C check of a downloaded public GCS prefix. usage: crc_check.py BUCKET PREFIX DIR"""
import json,urllib.request,urllib.parse,base64,sys,os,struct
import google_crc32c
b,p,d=sys.argv[1:4]
u=f"https://storage.googleapis.com/storage/v1/b/{b}/o?prefix={urllib.parse.quote(p,safe='')}&maxResults=1000"
for o in json.load(urllib.request.urlopen(u))["items"]:
    n=o["name"][len(p):]
    if not n or n.endswith("/"): continue
    c=google_crc32c.Checksum()
    with open(os.path.join(d,n),"rb") as f:
        while (x:=f.read(1<<24)): c.update(x)
    print("ok" if base64.b64encode(c.digest()).decode()==o["crc32c"] else "BAD",o["size"],n,flush=True)
