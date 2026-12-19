import pandas as pd
import numpy as np
from pathlib import Path

# 1. Настройки генерации
FILE_PATH = Path("data/aversauto_prices.xlsx")
OUTPUT_PATH = Path("data/historical_sales.xlsx")
START_DATE = "2024-01-01"
END_DATE = "2026-12-15"
RANDOM_SEED = 42

np.random.seed(RANDOM_SEED)

df_price = pd.read_excel(FILE_PATH, engine='openpyxl')

sku_col = "SKU_code"
price_col = "Price"

# Очистка и подготовка справочника SKU
catalog = df_price[[sku_col]].dropna().drop_duplicates().copy()
catalog.columns = ["sku"]
catalog["sku"] = catalog["sku"].astype(str).str.strip()

if price_col:
    price_map = df_price.dropna(subset=[sku_col]).groupby(sku_col)[price_col].median()
    catalog["base_price"] = catalog["sku"].map(price_map).fillna(1500.0)
else:
    # Если цены в файле нет, генерируем базовую цену от 300 до 25 000 руб. (логнормальное распределение)
    catalog["base_price"] = np.round(np.random.lognormal(mean=7.5, sigma=1.1, size=len(catalog)), -1)

# Ограничим выборку, если файл огромный (например, возьмем до 5000 SKU для скорости, уберите .head() если нужны все)
# catalog = catalog.head(5000)

# 3. Присваиваем каждому SKU "скорость продаж" (имитация ABC-групп: 10% хиты, 20% средние, 70% редкие)
n_skus = len(catalog)
probs = np.random.choice(
    [0.35, 0.08, 0.015],  # Вероятность продажи в конкретный день
    size=n_skus,
    p=[0.10, 0.20, 0.70]
)
catalog["daily_sale_prob"] = probs

# 4. Генерация сетки дат и продаж
dates = pd.date_range(start=START_DATE, end=END_DATE, freq="D")
sales_records = []

# Коэффициенты сезонности по месяцам (весна/осень — пики ТО и переобувки)
month_seasonality = {
    1: 0.75, 2: 0.85, 3: 1.15, 4: 1.25, 5: 1.10, 6: 0.95,
    7: 0.90, 8: 0.95, 9: 1.10, 10: 1.30, 11: 1.15, 12: 0.85
}

for current_date in dates:
    # Снижаем интенсивность продаж в выходные (суббота, воскресенье)
    weekend_factor = 0.65 if current_date.weekday() >= 5 else 1.0
    season_factor = month_seasonality[current_date.month]
    
    # Инфляционный/курсовой тренд цены (+8% в год от стартовой даты)
    years_passed = (current_date - pd.to_datetime(START_DATE)).days / 365.25
    price_trend = 1 + (0.08 * years_passed)
    
    # Вероятность покупки каждого товара в этот день
    effective_probs = np.clip(catalog["daily_sale_prob"] * season_factor * weekend_factor, 0, 0.95)
    sold_mask = np.random.rand(n_skus) < effective_probs
    
    sold_items = catalog[sold_mask].copy()
    if sold_items.empty:
        continue
        
    # Количество штук в чеке (чаще 1-2 шт., реже 4 шт. как комплект свечей/фильтров)
    qty = np.random.choice([1, 2, 4], size=len(sold_items), p=[0.75, 0.20, 0.05])
    
    # Итоговая цена с небольшим дневным шумом (±5%) и округлением до 10 руб.
    noise = np.random.uniform(0.95, 1.05, size=len(sold_items))
    unit_price = np.round(sold_items["base_price"] * price_trend * noise, -1)
    unit_price = np.maximum(unit_price, 50.0) # Минимальная цена 50 руб.
    
    day_df = pd.DataFrame({
        "date": current_date,
        "sku": sold_items["sku"].values,
        "qty": qty,
        "price": unit_price,
        "revenue": qty * unit_price
    })
    sales_records.append(day_df)

# 5. Сборка и сохранение результата
df_sales = pd.concat(sales_records, ignore_index=True)
df_sales.to_csv(OUTPUT_PATH, index=False, encoding="utf-8-sig")

print(f"Готово! Сгенерировано {len(df_sales):,} строк продаж для {n_skus:,} уникальных артикулов.")
print(f"Файл сохранен: {OUTPUT_PATH}")
print(df_sales.head(10))

