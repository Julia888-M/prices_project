import pandas as pd

# 1. Читаем локальный файл
df = pd.read_excel("data/aversauto_prices.xlsx", engine="openpyxl")

# 2. Ищем "Toyota" или "Тойота" в любой ячейке строки
mask = df.apply(
    lambda col: col.astype(str).str.contains(r"toyota|тойота", case=False, na=False)
).any(axis=1)

toyota_df = df[mask]

print(f"Найдено позиций Toyota: {len(toyota_df)}")
print(toyota_df.head(10))

# 3. Сохраняем выборку в отдельный Excel-файл
toyota_df.to_excel("data/toyota_only.xlsx", index=False, engine="openpyxl")
