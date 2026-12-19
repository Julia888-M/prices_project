import pandas as pd
import requests
from pathlib import Path
from urllib.parse import urljoin
from bs4 import BeautifulSoup
from io import BytesIO

# Target page and output path
PAGE_URL = "https://aversauto.ru/prices"
OUTPUT_FILE = Path("data/aversauto_prices.xlsx")

# Download the first available Excel file on the page
TARGET_CATEGORY = None

headers = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36"
}

response = requests.get(PAGE_URL, headers=headers, timeout=15)
response.raise_for_status()

soup = BeautifulSoup(response.text, "html.parser")
excel_links = []

for a_tag in soup.find_all("a", href=True):
    href=a_tag["href"]
    if href.lower().endswith((".xlsx", ".xls")):
        full_url = urljoin(PAGE_URL, href)
        title = a_tag.get_text(strip=True)
        excel_links.append((title, full_url))

if not excel_links:
    raise ValueError("No Excel links found on the page.")

print(f"Found {len(excel_links)} price list on the page.")

# select the matching category or pick the first one
selected_title, selected_url = excel_links[0]
if TARGET_CATEGORY:
    for title, irl in excel_links:
        if TARGET_CATEGORY.lower() in title.lower():
            selected_title, selected_url - title, url
            break
print(f"Downloading: {selected_title} -> {selected_url}")

# Download and parse the Excel file directly into pandas
file_response = requests.get(selected_url, headers=headers, timeout=30)
file_response.raise_for_status()

# Load into DataFrame
df = pd.read_excel(BytesIO(file_response.content), engine="openpyxl")

# Clean up completely empty rows and columns
df = df.dropna(how="all").dropna(axis=1, how="all")
df = df.rename ( columns = {
    "Автоаксессуары для автомобилей": "SKU_code",
    "Unnamed: 1": "SKU_name",
    "Unnamed: 2": "Price",
    "Unnamed: 3": "Price_date_start"
}
)

print("\nPreview of parsed data:")
print(df.head())

# Save locally
OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)
df.to_excel(OUTPUT_FILE, index=False, engine="openpyxl")

print(f"\nSaved locally to: {OUTPUT_FILE.resolve()}")