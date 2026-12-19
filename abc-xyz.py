import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

# 1. Настройки путей и параметров
INPUT_PATH = Path("/Users/julia/prices_project/data/historical_sales.csv")
OUTPUT_CSV = Path("/Users/julia/prices_project/data/abc_xyz_elasticity.csv")
OUTPUT_XLSX = Path("/Users/julia/prices_project/data/abc_xyz_elasticity.xlsx")
PLOT_PATH = Path("/Users/julia/prices_project/data/elasticity_curve.png")

FREQ = "M"           # Период агрегации: 'ME' (месяц) или 'W' (неделя)
TARGET_SKU = None     # Укажите конкретный артикул (например, "АТ73372") или оставьте None для автовыбора из группы A

# 2. Быстрая загрузка CSV (467 МБ прочитаются за ~2-3 секунды)
df = pd.read_csv(
    INPUT_PATH,
    usecols=["date", "sku", "qty", "price", "revenue"],
    dtype={"sku": "str", "qty": "float32", "price": "float32", "revenue": "float64"},
    parse_dates=["date"]
)
df["sku"] = df["sku"].str.strip()

# Агрегация до уровня (SKU + Период)
df["period"] = df["date"].dt.to_period(FREQ)
period_sales = df.groupby(["sku", "period"], as_index=False).agg(
    qty=("qty", "sum"),
    revenue=("revenue", "sum")
)
period_sales["avg_price"] = period_sales["revenue"] / period_sales["qty"]

# 3. Восстановление полной сетки периодов (для честного XYZ)
all_skus = period_sales["sku"].unique()
all_periods = pd.period_range(df["period"].min(), df["period"].max(), freq=FREQ)

full_grid = pd.MultiIndex.from_product([all_skus, all_periods], names=["sku", "period"]).to_frame(index=False)
grid_sales = full_grid.merge(period_sales, on=["sku", "period"], how="left")
grid_sales["qty"] = grid_sales["qty"].fillna(0)
grid_sales["revenue"] = grid_sales["revenue"].fillna(0)

# 4. Расчет ABC-XYZ анализа
abc_xyz = grid_sales.groupby("sku", as_index=False).agg(
    total_revenue=("revenue", "sum"),
    total_qty=("qty", "sum"),
    mean_qty=("qty", "mean"),
    std_qty=("qty", lambda x: np.std(x, ddof=0)),
    active_periods=("qty", lambda x: (x > 0).sum())
)

abc_xyz = abc_xyz.sort_values("total_revenue", ascending=False).reset_index(drop=True)
abc_xyz["cum_revenue_share"] = abc_xyz["total_revenue"].cumsum() / abc_xyz["total_revenue"].sum()

abc_xyz["ABC"] = np.select(
    [abc_xyz["cum_revenue_share"] <= 0.80, abc_xyz["cum_revenue_share"] <= 0.95],
    ["A", "B"],
    default="C"
)

abc_xyz["CV"] = np.where(abc_xyz["mean_qty"] > 0, abc_xyz["std_qty"] / abc_xyz["mean_qty"], np.nan)
abc_xyz["XYZ"] = np.select(
    [abc_xyz["CV"] <= 0.10, abc_xyz["CV"] <= 0.25],
    ["X", "Y"],
    default="Z"
)
abc_xyz["ABC_XYZ"] = abc_xyz["ABC"] + abc_xyz["XYZ"]

# 5. Расчет ценовой эластичности (PED) и параметров кривой Q = exp(alpha) * P^beta
def calc_price_elasticity(group: pd.DataFrame) -> pd.Series:
    valid = group[(group["qty"] > 0) & (group["avg_price"] > 0)]
    
    if len(valid) < 3 or valid["avg_price"].nunique() < 2:
        return pd.Series({"elasticity": np.nan, "intercept": np.nan, "elasticity_type": "Недостаточно данных"})
    
    ln_p = np.log(valid["avg_price"].values)
    ln_q = np.log(valid["qty"].values)
    
    if np.var(ln_p) < 1e-10:
        return pd.Series({"elasticity": np.nan, "intercept": np.nan, "elasticity_type": "Цена не менялась"})
    
    slope, intercept = np.polyfit(ln_p, ln_q, 1)
    
    if slope < -1.0:
        e_type = "Эластичный (чувствителен к цене)"
    elif -1.0 <= slope < 0:
        e_type = "Неэластичный (слабая реакция)"
    else:
        e_type = "Аномальный / Положительный"
        
    return pd.Series({
        "elasticity": round(slope, 3),
        "intercept": intercept,
        "elasticity_type": e_type
    })

elasticity_df = period_sales.groupby("sku").apply(calc_price_elasticity, include_groups=False).reset_index()

# 6. Объединение результатов и сохранение
result = abc_xyz.merge(elasticity_df, on="sku", how="left")
final_table = result.drop(columns=["intercept"])

final_table.to_csv(OUTPUT_CSV, index=False, encoding="utf-8-sig")
# В Excel сохраняем, если уникальных SKU меньше лимита Excel (1 млн строк)
if len(final_table) <= 1_048_575:
    final_table.to_excel(OUTPUT_XLSX, index=False, engine="openpyxl")

print(f"Готово! Обработано уникальных артикулов: {len(final_table):,}")
print("\nМатрица ABC-XYZ:")
print(pd.crosstab(final_table["ABC"], final_table["XYZ"], margins=True))

# 7. Построение графика кривой эластичности спроса
def plot_elasticity_curve(sku_code: str):
    row = result[result["sku"] == sku_code].iloc[0]
    sku_data = period_sales[(period_sales["sku"] == sku_code) & (period_sales["qty"] > 0)].copy()
    
    prices = sku_data["avg_price"].values
    qtys = sku_data["qty"].values
    beta = row["elasticity"]
    alpha = row["intercept"]
    
    p_grid = np.linspace(prices.min() * 0.92, prices.max() * 1.08, 100)
    q_curve = np.exp(alpha) * (p_grid ** beta)
    
    plt.figure(figsize=(10, 6))
    plt.scatter(prices, qtys, color="#1f77b4", alpha=0.75, s=65, label="Фактические продажи (по периодам)", zorder=3)
    plt.plot(p_grid, q_curve, color="#d62728", linewidth=2.5, 
             label=f"Кривая спроса: Q = {np.exp(alpha):.1f} · P^({beta})", zorder=2)
    
    plt.title(
        f"Кривая ценовой эластичности спроса — SKU: {sku_code} (Группа {row['ABC_XYZ']})\n"
        f"Коэффициент эластичности (PED): {beta} | {row['elasticity_type']}",
        fontsize=12, fontweight="bold", pad=12
    )
    plt.xlabel("Средняя цена реализации (руб.)", fontsize=11)
    plt.ylabel("Объем продаж за период (шт.)", fontsize=11)
    plt.grid(True, linestyle="--", alpha=0.5)
    plt.legend(fontsize=10)
    plt.tight_layout()
    
    plt.savefig(PLOT_PATH, dpi=150)
    plt.show()
    print(f"График сохранен: {PLOT_PATH}")

# Автовыбор SKU из группы A с отрицательной эластичностью (или по TARGET_SKU)
if TARGET_SKU and TARGET_SKU in result["sku"].values:
    selected_sku = TARGET_SKU
else:
    candidates = result[(result["elasticity"].notna()) & (result["elasticity"] < 0)]
    if candidates.empty:
        candidates = result[result["elasticity"].notna()]
    selected_sku = candidates.iloc[0]["sku"] if not candidates.empty else None

if selected_sku:
    plot_elasticity_curve(selected_sku)




