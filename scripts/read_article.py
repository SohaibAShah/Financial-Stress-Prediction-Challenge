import urllib.request
import re

url = "https://zindi.africa/learn/introducing-multi-metric-evaluation-or-one-metric-to-rule-them-all"
req = urllib.request.Request(url, headers={'User-Agent': 'Mozilla/5.0'})
try:
    with urllib.request.urlopen(req, timeout=10) as resp:
        html = resp.read().decode('utf-8', errors='ignore')
    # strip tags
    text = re.sub(r'<[^>]+>', ' ', html)
    text = re.sub(r'\s+', ' ', text)
    print("Article preview:")
    for sent in text.split('.'):
        if any(w in sent.lower() for w in ['metric', 'loss', 'auc', 'formula', 'weight', 'score', 'average']):
            print("-", sent.strip())
except Exception as e:
    print("Error:", e)
