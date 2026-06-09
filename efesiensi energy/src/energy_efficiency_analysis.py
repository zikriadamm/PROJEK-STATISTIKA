# Import libraries
import os
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg') # Set non-interactive backend to prevent blocking on plt.show()
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score

# 1. Load Dataset dengan deteksi path dinamis
csv_path = "../dataset/ENB2012_data.csv"
if not os.path.exists(csv_path):
    csv_path = "dataset/ENB2012_data.csv"

if not os.path.exists(csv_path):
    # Fallback ke absolute path atau relative path terdekat
    csv_path = os.path.join(os.path.dirname(__file__), "..", "dataset", "ENB2012_data.csv")

print(f"==================================================")
print(f"Membaca dataset dari: {csv_path}...")
df = pd.read_csv(csv_path)
print(f"Dataset berhasil dimuat. Ukuran: {df.shape[0]} baris, {df.shape[1]} kolom.")
print(f"==================================================\n")

# Ganti nama kolom untuk kejelasan analisis
column_names = {
    'X1': 'Relative_Compactness',
    'X2': 'Surface_Area',
    'X3': 'Wall_Area',
    'X4': 'Roof_Area',
    'X5': 'Overall_Height',
    'X6': 'Orientation',
    'X7': 'Glazing_Area',
    'X8': 'Glazing_Area_Distribution',
    'Y1': 'Heating_Load',
    'Y2': 'Cooling_Load'
}
df.rename(columns=column_names, inplace=True)

# 2. Eksplorasi Data Singkat (EDA)
print("--- 5 Baris Pertama Data ---")
print(df.head())
print("\n--- Deskripsi Statistik Fitur Utama ---")
print(df[['Relative_Compactness', 'Overall_Height', 'Heating_Load', 'Cooling_Load']].describe())
print("==================================================\n")

# 3. Membagi Variabel Eksplanatori (X) dan Target (y)
# Kita memiliki 8 fitur bangunan (X) dan 2 target beban energi (y1: Heating Load, y2: Cooling Load)
X = df.drop(columns=['Heating_Load', 'Cooling_Load'])
y_heating = df['Heating_Load']
y_cooling = df['Cooling_Load']

# Train-test split (80% training, 20% testing)
X_train, X_test, y_heat_train, y_heat_test = train_test_split(X, y_heating, test_size=0.2, random_state=42)
_, _, y_cool_train, y_cool_test = train_test_split(X, y_cooling, test_size=0.2, random_state=42)

# 4. Melatih Model Regresi Linear untuk Heating Load & Cooling Load
model_heating = LinearRegression()
model_cooling = LinearRegression()

print("Melatih model Regresi Linear untuk Heating Load...")
model_heating.fit(X_train, y_heat_train)

print("Melatih model Regresi Linear untuk Cooling Load...")
model_cooling.fit(X_train, y_cool_train)
print("Pelatihan model selesai.")

# 5. Evaluasi Performa Model
# Prediksi
y_heat_pred = model_heating.predict(X_test)
y_cool_pred = model_cooling.predict(X_test)

# Metrik Evaluasi
r2_heat = r2_score(y_heat_test, y_heat_pred)
mse_heat = mean_squared_error(y_heat_test, y_heat_pred)

r2_cool = r2_score(y_cool_test, y_cool_pred)
mse_cool = mean_squared_error(y_cool_test, y_cool_pred)

print(f"\n--- Evaluasi Model Regresi ---")
print(f"[Heating Load] R-squared (R2): {r2_heat:.4f} ({r2_heat*100:.2f}%), MSE: {mse_heat:.4f}")
print(f"[Cooling Load] R-squared (R2): {r2_cool:.4f} ({r2_cool*100:.2f}%), MSE: {mse_cool:.4f}")
print("==================================================\n")

# Koefisien untuk Heating Load
print("--- Koefisien Fitur (Beban Pemanas / Heating Load) ---")
coef_df = pd.DataFrame({
    'Fitur': X.columns,
    'Koefisien': model_heating.coef_
}).sort_values(ascending=False, by='Koefisien')
print(coef_df)
print(f"Intercept: {model_heating.intercept_:.4f}")
print("==================================================\n")

# 6. Simulasi Prediksi Bangunan Baru (Skenario)
# Skenario 1: Bangunan Kompak Tinggi (Relative Compactness tinggi, Tinggi 7m, Glazing Area kecil)
# Skenario 2: Bangunan Melebar Rendah (Relative Compactness rendah, Tinggi 3.5m, Glazing Area besar)
building_1 = pd.DataFrame([[0.90, 563.5, 318.5, 122.5, 7.0, 3.0, 0.10, 1.0]], columns=X.columns)
building_2 = pd.DataFrame([[0.65, 735.0, 343.0, 220.5, 3.5, 3.0, 0.40, 4.0]], columns=X.columns)

pred_heat_1 = model_heating.predict(building_1)[0]
pred_cool_1 = model_cooling.predict(building_1)[0]

pred_heat_2 = model_heating.predict(building_2)[0]
pred_cool_2 = model_cooling.predict(building_2)[0]

print("--- Hasil Prediksi Energi Bangunan Baru ---")
print(f"Bangunan 1 (Kompak & Tinggi)  -> Prediksi Heating Load: {pred_heat_1:.2f} kW, Cooling Load: {pred_cool_1:.2f} kW")
print(f"Bangunan 2 (Melebar & Rendah) -> Prediksi Heating Load: {pred_heat_2:.2f} kW, Cooling Load: {pred_cool_2:.2f} kW")
print("==================================================\n")

# 7. Visualisasi Hasil Aktual vs Prediksi (Side-by-Side)
print("Membuat visualisasi perbandingan Aktual vs Prediksi...")
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6), dpi=100)

# Plot Heating Load
ax1.scatter(y_heat_test, y_heat_pred, color='#e74c3c', alpha=0.6, edgecolors='k')
ax1.plot([y_heat_test.min(), y_heat_test.max()], [y_heat_test.min(), y_heat_test.max()], 'k--', lw=2)
ax1.set_xlabel('Beban Aktual (Heating Load - kW)', fontsize=11, fontweight='bold')
ax1.set_ylabel('Beban Prediksi (Heating Load - kW)', fontsize=11, fontweight='bold')
ax1.set_title(f'Heating Load: Aktual vs Prediksi\n(R2 = {r2_heat*100:.1f}%)', fontsize=12, fontweight='bold')
ax1.grid(True, linestyle='--', alpha=0.5)

# Plot Cooling Load
ax2.scatter(y_cool_test, y_cool_pred, color='#3498db', alpha=0.6, edgecolors='k')
ax2.plot([y_cool_test.min(), y_cool_test.max()], [y_cool_test.min(), y_cool_test.max()], 'k--', lw=2)
ax2.set_xlabel('Beban Aktual (Cooling Load - kW)', fontsize=11, fontweight='bold')
ax2.set_ylabel('Beban Prediksi (Cooling Load - kW)', fontsize=11, fontweight='bold')
ax2.set_title(f'Cooling Load: Aktual vs Prediksi\n(R2 = {r2_cool*100:.1f}%)', fontsize=12, fontweight='bold')
ax2.grid(True, linestyle='--', alpha=0.5)

plt.suptitle('Evaluasi Regresi Linear: Efisiensi Energi Bangunan (ENB2012)', fontsize=14, fontweight='bold', y=0.98)
plt.tight_layout()

# Simpan grafik
plot_output_path = os.path.join(os.path.dirname(__file__), "energy_regression_plot.png")
plt.savefig(plot_output_path, bbox_inches='tight')
print(f"Visualisasi plot berhasil disimpan di: {plot_output_path}")

plt.show()
