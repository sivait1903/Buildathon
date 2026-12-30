import re, requests
from bs4 import BeautifulSoup

URL = "https://agritech.tnau.ac.in/expert_system/paddy/Schemes.html"

def clean(t):
    return re.sub(r"[ \t\xa0]+", " ", t).strip()

def scrape(out="schemes.md"):
    html = requests.get(URL, timeout=30, headers={"User-Agent": "Mozilla/5.0"}).text
    soup = BeautifulSoup(html, "lxml")
    for t in soup(["script", "style"]): t.decompose()

    lines = []
    for tr in soup.find_all("tr"):
        if tr.find("tr"):            # skip wrapper rows that contain nested tables
            continue
        cells = [clean(td.get_text(" ", strip=True)) for td in tr.find_all("td")]
        cells = [c for c in cells if c and c != "Top"]
        if not cells: continue
        if len(cells) == 1:
            lines.append(cells[0])
        elif len(cells) == 2 and cells[0] in ("Name of Scheme", "Project Area",
                "Details of Works", "Benefits offered (Subsidy)", "Eligibility",
                "Officer to be approached", "Area of operation"):
            lines.append(f"**{cells[0]}:** {cells[1]}")
        else:
            lines.append(" | ".join(cells))
    text = "\n".join(lines)

    text = text.split("Kerala")[0] if "Kerala" in text else text   # keep Tamil Nadu only

    md = ["# Tamil Nadu Paddy Schemes (TNAU Agritech Portal)\n",
          f"Source: {URL}\n"]
    for line in text.splitlines():
        if re.match(r"^(I{1,3}\.|IV\.)\s", line):
            md.append(f"\n## {line}\n")
        elif re.match(r"^\d+\.\s", line):
            md.append(f"\n### {line}\n")
        else:
            md.append(line + "\n")
    open(out, "w", encoding="utf-8").write("\n".join(md))
    return out

if __name__ == "__main__":
    print("saved", scrape())