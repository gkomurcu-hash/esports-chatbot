import requests
from bs4 import BeautifulSoup

url = "https://www.oc.edu/student-life/clubs-organizations/club-sports/esports"

response = requests.get(url)
soup = BeautifulSoup(response.text, "html.parser")
text = soup.get_text(separator="\n", strip=True)

open("data/esports_page.txt", "w", encoding="utf-8").write(text)
print(text[:500])
