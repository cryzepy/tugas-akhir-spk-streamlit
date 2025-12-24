import pandas as pd
import numpy as np
import streamlit as st

# 1. Konfigurasi Halaman
st.set_page_config(page_title="SPK Pemain: SAW & TOPSIS", layout="wide")

# 1. Hardcode Data
data = [
     ["Simon Adingra", 2, 2, 18, 0, 0],
    ["Carlos Alcaraz", 2, 3, 42, 4, 0],
    ["Miguel Almirón", 0, 0, 6, 0, 0],
    ["Will Alves", 0, 0, 0, 0, 0],
    ["Samuel Amo-Ameyaw", 0, 0, 0, 1, 0],
    ["Michail Antonio", 1, 1, 18, 1, 0],
    ["Cameron Archer", 2, 0, 14, 0, 0],
    ["Adam Armstrong", 2, 2, 21, 4, 0],
    ["Taiwo Awoniyi", 1, 0, 7, 0, 0],
    ["Jordan Ayew", 0, 0, 0, 1, 0],
    ["Jordan Ayew", 5, 0, 46, 5, 0],
    ["Leon Bailey", 1, 2, 35, 3, 0],
    ["Harvey Barnes", 9, 4, 83, 0, 0],
    ["Jean-Ricner Bellegarde", 2, 7, 43, 3, 0],
    ["Beto", 8, 0, 16, 2, 0],
    ["Oscar Bobb", 0, 0, 1, 0, 0],
    ["Jarrod Bowen", 13, 8, 91, 1, 0],
    ["Ben Brereton", 0, 0, 9, 1, 0],
    ["Nathan Broadhead", 2, 0, 14, 1, 0],
    ["Armando Broja", 0, 0, 2, 1, 0],
    ["David Brooks", 2, 0, 35, 3, 0],
    ["Emi Buendía", 0, 0, 7, 1, 0],
    ["Facundo Buonanotte", 5, 2, 54, 8, 0],
    ["Wes Burns", 0, 1, 8, 1, 0],
    ["Nathan Butler-Oyedeji", 0, 0, 0, 0, 0],
    ["Dominic Calvert-Lewin", 3, 1, 20, 2, 0],
    ["Fabio Carvalho", 2, 1, 17, 1, 0],
    ["Conor Chaplin", 1, 1, 29, 2, 0],
    ["Youssef Chermiti", 0, 0, 1, 1, 0],
    ["Federico Chiesa", 0, 0, 3, 0, 0],
    ["Jack Clarke", 0, 4, 44, 2, 0],
    ["Maxwel Cornet", 0, 0, 0, 1, 0],
    ["Matheus Cunha", 15, 6, 144, 4, 0],
    ["Patson Daka", 1, 0, 8, 0, 0],
    ["Mikkel Damsgaard", 2, 10, 234, 2, 0],
    ["Danilo", 0, 0, 11, 0, 0],
    ["Kevin De Bruyne", 4, 7, 157, 2, 0],
    ["Bobby De Cordova-Reid", 1, 2, 15, 2, 0],
    ["Liam Delap", 12, 2, 30, 11, 0],
    ["Kiernan Dewsbury-Hall", 0, 1, 14, 0, 0],
    ["Amad Diallo", 8, 6, 60, 5, 0],
    ["Luis Díaz", 13, 5, 110, 2, 0],
    ["Tyler Dibling", 2, 0, 64, 6, 0],
    ["Jeremy Doku", 3, 6, 69, 1, 0],
    ["Nicolás Domínguez", 0, 1, 83, 9, 0],
    ["Jáder Durán", 7, 0, 13, 3, 1],
    ["Claudio Echeverri", 0, 0, 1, 0, 0],
    ["Odsonne Édouard", 0, 0, 4, 0, 0],
    ["Odsonne Édouard", 0, 0, 1, 0, 0],
    ["Samuel Edozie", 0, 0, 4, 1, 0]
]

columns = ['Player', 'Gls', 'Ast', 'PrgP', 'CrdY', 'CrdR']
df = pd.DataFrame(data, columns=columns)
df.index = df.index + 1  # Mengatur index dimulai dari 1

# 3. Definisi Kriteria & Bobot 
# Bobot: Goal=3, Assist=2, PrgP=1, CrdY=1, CrdR=2 (Total 9)
weights = np.array([3, 2, 1, 1, 2]) 
is_benefit = [True, True, True, False, False]

# Ambil nama kriteria (tanpa Player)
criteria = np.array(columns[1:])

# Konversi benefit / cost ke string
criteria_type = np.where(is_benefit, "Benefit", "Cost")

# Gabungkan menjadi data (array)
data_bobot = np.column_stack((criteria, weights, criteria_type))

df_weights = pd.DataFrame(
    data_bobot,
    columns=["Kriteria", "Bobot", "Jenis"]
)

def topsis_normalize(df: pd.DataFrame, criteria_cols: list[str]) -> pd.DataFrame:
    """
    Normalisasi TOPSIS (vector normalization):
        r_ij = x_ij / sqrt(sum_i x_ij^2)

    Parameters
    ----------
    df : DataFrame berisi data alternatif (termasuk kolom Player).
    criteria_cols : list nama kolom numerik kriteria (contoh: ['Gls','Ast','PrgP','CrdY','CrdR'])

    Returns
    -------
    DataFrame normalisasi TOPSIS untuk kolom kriteria.
    """
    X = df[criteria_cols].astype(float).to_numpy()

    # Penyebut per kolom: sqrt(sum kuadrat)
    denom = np.sqrt((X ** 2).sum(axis=0))

    # Hindari pembagian dengan nol
    denom = np.where(denom == 0, 1.0, denom)

    R = X / denom
    return pd.DataFrame(R, columns=criteria_cols, index=df.index)

def topsis_weighted_matrix(
    df_normalized: pd.DataFrame,
    weights: np.ndarray
) -> pd.DataFrame:
    """
    Matriks Terbobot TOPSIS:
        v_ij = w_j * r_ij

    Parameters
    ----------
    df_normalized : DataFrame hasil normalisasi TOPSIS
    weights : numpy array bobot kriteria (jumlah = 1)

    Returns
    -------
    DataFrame matriks keputusan terbobot
    """
    W = weights.astype(float)

    # Validasi
    if df_normalized.shape[1] != len(W):
        raise ValueError("Jumlah bobot tidak sama dengan jumlah kriteria")

    V = df_normalized.to_numpy() / W
    return pd.DataFrame(V, columns=df_normalized.columns, index=df_normalized.index)

def topsis_ideal_distances(
    df_weighted: pd.DataFrame,
    is_benefit: list[bool]
) -> tuple[pd.DataFrame, pd.Series, pd.Series]:
    """
    Menghitung solusi ideal A+ dan A-, lalu jarak Euclidean D+ dan D-.

    A+ (ideal positif):
      - Benefit: max kolom
      - Cost   : min kolom
    A- (ideal negatif):
      - Benefit: min kolom
      - Cost   : max kolom

    D+ = sqrt(sum_j (v_ij - A+_j)^2)
    D- = sqrt(sum_j (v_ij - A-_j)^2)

    Returns
    -------
    df_dist : DataFrame berisi D_plus dan D_minus per alternatif (index sama)
    ideal_plus : Series berisi nilai A+ per kriteria
    ideal_minus: Series berisi nilai A- per kriteria
    """
    V = df_weighted.astype(float).to_numpy()

    if df_weighted.shape[1] != len(is_benefit):
        raise ValueError("Panjang is_benefit harus sama dengan jumlah kolom kriteria")

    is_benefit_arr = np.array(is_benefit, dtype=bool)

    col_max = V.max(axis=0)
    col_min = V.min(axis=0)

    # A+ dan A- sesuai benefit/cost
    ideal_plus = np.where(is_benefit_arr, col_max, col_min)
    ideal_minus = np.where(is_benefit_arr, col_min, col_max)

    # Jarak Euclidean
    d_plus = np.sqrt(((V - ideal_plus) ** 2).sum(axis=1))
    d_minus = np.sqrt(((V - ideal_minus) ** 2).sum(axis=1))

    df_dist = pd.DataFrame(
        {"D_plus": d_plus, "D_minus": d_minus},
        index=df_weighted.index
    )

    ideal_plus_s = pd.Series(ideal_plus, index=df_weighted.columns, name="**Ideal Positif (A+)**")
    ideal_minus_s = pd.Series(ideal_minus, index=df_weighted.columns, name="**Ideal Negatif (A-)**")

    return df_dist, ideal_plus_s, ideal_minus_s

def hasil_perankingan(df, distance_plus, distance_minus):
    # Menghitung nilai perankingan
    score = distance_minus / (distance_plus + distance_minus)
    
    # Menambahkan skor ke dataframe dan mengurutkan berdasarkan skor
    df['Ranking'] = score
    df = df.sort_values(by='Ranking', ascending=False)
    
    # Menambahkan kolom nomor ranking
    df['Ranking Number'] = range(1, len(df) + 1)
    
    # Menampilkan hanya kolom Player, Ranking Number, dan Ranking
    return df[['Player', 'Ranking Number', 'Ranking']]

def normalisasi_saw(df, is_benefit):
    # Menyalin DataFrame agar data asli tetap aman
    norm_df = df.iloc[:, 1:].copy()
    
    for i, col in enumerate(norm_df.columns):
        if is_benefit[i]:
            # Untuk kriteria menguntungkan, normalisasi dengan MAX
            norm_df[col] = norm_df[col] / norm_df[col].max()
        else:
            # Untuk kriteria tidak menguntungkan, gunakan rumus baru
            max_val = norm_df[col].max()
            min_val = norm_df[col].min()
            norm_df[col] = (max_val - norm_df[col]) / (max_val - min_val)
    
    return pd.concat([df[['Player']], norm_df], axis=1)

def hitung_nilai_saw(df_normalized, weights):
    # Mengambil kolom numerik yang sudah dinormalisasi, mengabaikan 'Player'
    kriteria_df = df_normalized.iloc[:, 1:]  # Mengambil semua kolom kecuali 'Player'

    # Mengalikan setiap nilai normalisasi dengan bobot yang sesuai
    skor = kriteria_df * weights
    
    # Menjumlahkan skor untuk setiap pemain
    df_normalized['Total Score'] = skor.sum(axis=1)  # Menjumlahkan hasil perkalian untuk setiap baris
    
    return df_normalized[['Player', 'Total Score']]  # Mengembalikan kolom 'Player' dan 'Total Score'

def normalisasi_bobot(weights):
    # Menghitung jumlah total bobot
    total_weight = np.sum(weights)
    
    # Normalisasi bobot dengan membagi setiap bobot dengan total bobot
    normalized_weights = weights / total_weight
    
    return normalized_weights

def hitung_nilai_saw(df_normalized, weights):
    # Normalisasi bobot kriteria
    normalized_weights = normalisasi_bobot(weights)
    
    # Mengambil kolom numerik yang sudah dinormalisasi, mengabaikan 'Player'
    kriteria_df = df_normalized.iloc[:, 1:]  # Mengambil semua kolom kecuali 'Player'
    
    # Mengalikan setiap nilai normalisasi dengan bobot yang sudah dinormalisasi
    skor = kriteria_df * normalized_weights
    
    # Menjumlahkan skor untuk setiap pemain
    df_normalized['Total Score'] = skor.sum(axis=1)  # Menjumlahkan hasil perkalian untuk setiap baris
    
    return df_normalized[['Player', 'Total Score']]  # Mengembalikan kolom 'Player' dan 'Total Score'

def perankingan(df_scores):
    # Mengurutkan pemain berdasarkan Total Score dari yang tertinggi
    df_scores_sorted = df_scores.sort_values(by='Total Score', ascending=False)
    
    # Menambahkan kolom 'Ranking' yang menunjukkan urutan peringkat
    df_scores_sorted['Ranking'] = range(1, len(df_scores_sorted) + 1)
    
    return df_scores_sorted[['Ranking', 'Player', 'Total Score']]





# Judul utama
st.markdown(
    """
    <h1 style="text-align:center;">
        Sistem Pendukung Keputusan Pemilihan Pemain Depan Sepak Bola<br>
        dengan Serangan Terbaik Menggunakan Algoritma TOPSIS dan SAW
    </h1>
    """,
    unsafe_allow_html=True
)

# Garis pemisah
st.markdown("---")
st.title("⚽ Perbandingan Metode SAW vs TOPSIS")

st.subheader("Kriteria dan Bobot")
st.dataframe(df_weights, use_container_width=True)

method = st.sidebar.selectbox(
    "Pilih Metode",
    ["SAW", "TOPSIS"]
)

# Menampilkan deskripsi untuk setiap kolom
st.markdown("""
### Penjelasan Kolom:

1. **Player**: Nama pemain sepak bola.
2. **Gls (Goals)**: Jumlah gol yang dicetak oleh pemain dalam pertandingan.
3. **Ast (Assists)**: Jumlah assist yang diberikan oleh pemain kepada rekan setim.
4. **PrgP (Progressive Passes)**: Jumlah operan progresif yang dilakukan pemain. Operan progresif adalah operan yang mengarah ke depan dengan tujuan menciptakan peluang.
5. **CrdY (Yellow Cards)**: Jumlah kartu kuning yang diterima pemain selama pertandingan.
6. **CrdR (Red Cards)**: Jumlah kartu merah yang diterima pemain selama pertandingan.
""")

if method == "SAW":
    st.header("Proses Metode SAW")

    st.subheader("Matriks Keputusan")
    st.dataframe(df)

    st.subheader("Normalisasi SAW")
    df_normalized_saw = normalisasi_saw(df, is_benefit)
    st.dataframe(df_normalized_saw)

    st.subheader("Menghitung Nilai (Total Score) dan Perankingan")    

    st.subheader("Hasil Perankingan")
    df_score_saw = hitung_nilai_saw(df_normalized_saw, weights)
    df_rank_saw = perankingan(df_score_saw)
    st.dataframe(df_rank_saw)
    
    st.info("SAW: Penjumlahan linear terbobot.")


elif method == "TOPSIS":
    st.header("Proses Metode TOPSIS")

    st.subheader("Matriks Keputusan")
    st.dataframe(df)

    st.subheader("Normalisasi TOPSIS")
    df_normalized_topsis = topsis_normalize(df, columns[1:])
    st.dataframe(df_normalized_topsis)

    st.subheader("Matriks Terbobot")
    df_weighted = topsis_weighted_matrix(df_normalized_topsis, weights)
    st.dataframe(df_weighted)

    st.subheader("Solusi Ideal")
    df_distance = topsis_ideal_distances(df_weighted, is_benefit)
    df_distance_plus = df_distance[1]
    df_distance_minus = df_distance[2]

    col1, col2 = st.columns(2)
    with col1:
        st.markdown("**Ideal Positif (A+)**")
        st.dataframe(df_distance_plus.to_frame())
    with col2:
        st.markdown("**Ideal Negatif (A-)**")
        st.dataframe(df_distance_minus.to_frame())
    
    st.subheader("jarak alternatif dengan solusi ideal positif dan negatif")
    df_distances = df_distance[0]
    st.dataframe(df_distances)


    st.subheader("Hasil Perankingan")
    df_rank_topsis = hasil_perankingan(df, df_distances["D_plus"], df_distances["D_minus"])
    st.dataframe(df_rank_topsis)

    st.info("TOPSIS: Jarak terdekat ke ideal positif dan terjauh dari ideal negatif.")




# Sidebar filter sederhana
st.sidebar.header("Filter")
min_gls = st.sidebar.number_input("Minimal Goals (Gls)", min_value=0, value=0, step=1)
min_ast = st.sidebar.number_input("Minimal Assist (Ast)", min_value=0, value=0, step=1)
search_name = st.sidebar.text_input("Cari nama pemain", value="")

filtered = df[(df["Gls"] >= min_gls) & (df["Ast"] >= min_ast)]
if search_name.strip():
    filtered = filtered[filtered["Player"].str.contains(search_name, case=False, na=False)]

st.subheader("Tabel Data Pemain")
st.dataframe(filtered, use_container_width=True)

# Ringkasan
st.subheader("Ringkasan")
c1, c2, c3, c4 = st.columns(4)
c1.metric("Jumlah Baris", len(filtered))
c2.metric("Total Goals", int(filtered["Gls"].sum()))
c3.metric("Total Assist", int(filtered["Ast"].sum()))
c4.metric("Total Kartu Kuning", int(filtered["CrdY"].sum()))