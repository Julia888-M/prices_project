import os
import pandas as pd

path = "data/historical_sales.xlsx"
print(f"Размер файла: {os.path.getsize(path) / (1024*1024):.1f} МБ")

# Быстрая проверка через openpyxl в режиме только для чтения (не грузит память)
import openpyxl
wb = openpyxl.load_workbook(path, read_only=True)
ws = wb.active
print(f"Лист: {ws.title}, строк: {ws.max_row:,}, столбцов: {ws.max_column}")