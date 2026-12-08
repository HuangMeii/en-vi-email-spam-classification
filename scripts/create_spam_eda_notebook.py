from pathlib import Path
import nbformat as nbf


ROOT = Path(r"D:\OldLapData\Email-Spam")
CSV_PATH = ROOT / "data" / "raw" / "spam_mails_fair_2025" / "data" / "spam_ham_dataset.csv"
OUTPUT_DIR = ROOT / "data" / "processed"
FIGURE_DIR = OUTPUT_DIR / "figures"
NOTEBOOK_PATH = ROOT / "notebooks" / "spam_mails_eda.ipynb"

nb = nbf.v4.new_notebook()
nb["metadata"] = {
    "kernelspec": {
        "display_name": "Python 3",
        "language": "python",
        "name": "python3",
    },
    "language_info": {"name": "python", "version": "3"},
}

cells = [
    nbf.v4.new_markdown_cell(
        "# EDA - Spam Mails Dataset (FAIR 2025)\n\n"
        "Phân tích khám phá dữ liệu email tiếng Anh gốc của dự án FAIR "
        "Spam Mail Classification. Notebook kiểm tra chất lượng dữ liệu, "
        "mất cân bằng nhãn, độ dài văn bản và từ khóa theo từng lớp."
    ),
    nbf.v4.new_code_cell(
        "from pathlib import Path\n"
        "import re\n"
        "from collections import Counter\n"
        "\n"
        "import matplotlib.pyplot as plt\n"
        "import numpy as np\n"
        "import pandas as pd\n"
        "\n"
        "pd.set_option(\"display.max_colwidth\", 200)\n"
        "\n"
        f"ROOT = Path(r\"{ROOT}\")\n"
        f"CSV_PATH = Path(r\"{CSV_PATH}\")\n"
        f"OUTPUT_DIR = Path(r\"{OUTPUT_DIR}\")\n"
        f"FIGURE_DIR = Path(r\"{FIGURE_DIR}\")\n"
        "OUTPUT_DIR.mkdir(parents=True, exist_ok=True)\n"
        "FIGURE_DIR.mkdir(parents=True, exist_ok=True)\n"
        "\n"
        "print(CSV_PATH)"
    ),
    nbf.v4.new_markdown_cell("## 1. Tải dữ liệu và kiểm tra schema"),
    nbf.v4.new_code_cell(
        "df = pd.read_csv(CSV_PATH)\n"
        "df.shape, df.columns.tolist(), df.dtypes"
    ),
    nbf.v4.new_code_cell(
        "df.head(5)"
    ),
    nbf.v4.new_markdown_cell("## 2. Kiểm tra chất lượng dữ liệu"),
    nbf.v4.new_code_cell(
        "quality = pd.DataFrame({\n"
        "    \"rows\": [len(df)],\n"
        "    \"missing_values\": [int(df.isna().sum().sum())],\n"
        "    \"duplicate_text_rows\": [int(df[\"text\"].duplicated().sum())],\n"
        "    \"duplicate_ids\": [int(df[\"Unnamed: 0\"].duplicated().sum())],\n"
        "    \"empty_text_rows\": [int(df[\"text\"].fillna(\"\").str.strip().eq(\"\").sum())],\n"
        "    \"label_num_mismatches\": [int(((df[\"label\"] == \"spam\").astype(int) != df[\"label_num\"]).sum())],\n"
        "})\n"
        "quality.to_csv(OUTPUT_DIR / \"spam_mails_quality.csv\", index=False)\n"
        "quality"
    ),
    nbf.v4.new_markdown_cell("## 3. Phân bố nhãn"),
    nbf.v4.new_code_cell(
        "label_counts = df[\"label\"].value_counts().rename_axis(\"label\").reset_index(name=\"count\")\n"
        "label_counts[\"percent\"] = 100 * label_counts[\"count\"] / label_counts[\"count\"].sum()\n"
        "label_counts.to_csv(OUTPUT_DIR / \"spam_mails_label_distribution.csv\", index=False)\n"
        "\n"
        "fig, ax = plt.subplots(figsize=(7, 5))\n"
        "ax.bar(label_counts[\"label\"], label_counts[\"count\"], color=[\"#4C78A8\", \"#F58518\"])\n"
        "ax.set_title(\"Phân bố nhãn Spam/Ham\")\n"
        "ax.set_xlabel(\"Nhãn\")\n"
        "ax.set_ylabel(\"Số email\")\n"
        "for i, row in label_counts.iterrows():\n"
        "    ax.text(i, row[\"count\"] + 50, f\"{row['count']} ({row['percent']:.1f}%)\", ha=\"center\")\n"
        "fig.tight_layout()\n"
        "fig.savefig(FIGURE_DIR / \"label_distribution.png\", dpi=150)\n"
        "plt.show()\n"
        "\n"
        "label_counts"
    ),
    nbf.v4.new_markdown_cell("## 4. Độ dài email"),
    nbf.v4.new_code_cell(
        "df = df.copy()\n"
        "df[\"char_count\"] = df[\"text\"].fillna(\"\").str.len()\n"
        "df[\"word_count\"] = df[\"text\"].fillna(\"\").str.split().str.len()\n"
        "\n"
        "length_stats = df.groupby(\"label\")[[\"char_count\", \"word_count\"]].agg([\"count\", \"mean\", \"median\", \"min\", \"max\"])\n"
        "length_stats.to_csv(OUTPUT_DIR / \"spam_mails_length_stats.csv\")\n"
        "\n"
        "fig, axes = plt.subplots(1, 2, figsize=(12, 5))\n"
        "for label, color in [(\"ham\", \"#4C78A8\"), (\"spam\", \"#F58518\")]:\n"
        "    subset = df[df[\"label\"] == label]\n"
        "    axes[0].hist(subset[\"char_count\"], bins=40, alpha=0.55, label=label, color=color)\n"
        "    axes[1].hist(subset[\"word_count\"], bins=40, alpha=0.55, label=label, color=color)\n"
        "axes[0].set_title(\"Phân bố độ dài theo ký tự\")\n"
        "axes[1].set_title(\"Phân bố độ dài theo từ\")\n"
        "for ax in axes:\n"
        "    ax.set_xlabel(\"Độ dài\")\n"
        "    ax.set_ylabel(\"Số email\")\n"
        "    ax.legend()\n"
        "fig.tight_layout()\n"
        "fig.savefig(FIGURE_DIR / \"text_length_distribution.png\", dpi=150)\n"
        "plt.show()\n"
        "\n"
        "length_stats"
    ),
    nbf.v4.new_markdown_cell("## 5. Từ khóa phổ biến theo từng lớp"),
    nbf.v4.new_code_cell(
        "stopwords = set(\"\"\"\n"
        "a about after all also am an and any are as at be because been before being between both but by\n"
        "can could did do does doing down during each few for from further had has have having he her here\n"
        "hers himself his how i if in into is it its itself just me more most my myself no nor not of off\n"
        "on once only or other ought our ours ourselves out over own re s same she should so some subject\n"
        "such t than that the their theirs them themselves then there these they this those through to too\n"
        "under until up us very was we were what when where which while who whom why with would y you your\n"
        "yours yourself yourselves com http https www\n"
        "\"\"\".split())\n"
        "\n"
        "def top_words(texts, n=20):\n"
        "    tokens = []\n"
        "    for text in texts:\n"
        "        tokens.extend(re.findall(r\"[a-zA-Z]{3,}\", str(text).lower()))\n"
        "    counts = Counter(t for t in tokens if t not in stopwords)\n"
        "    return pd.DataFrame(counts.most_common(n), columns=[\"word\", \"count\"])\n"
        "\n"
        "top_ham = top_words(df.loc[df[\"label\"] == \"ham\", \"text\"])\n"
        "top_spam = top_words(df.loc[df[\"label\"] == \"spam\", \"text\"])\n"
        "top_ham.insert(0, \"label\", \"ham\")\n"
        "top_spam.insert(0, \"label\", \"spam\")\n"
        "top_tokens = pd.concat([top_ham, top_spam], ignore_index=True)\n"
        "top_tokens.to_csv(OUTPUT_DIR / \"spam_mails_top_tokens.csv\", index=False)\n"
        "\n"
        "fig, axes = plt.subplots(1, 2, figsize=(14, 6))\n"
        "for ax, table, title in [(axes[0], top_ham, \"Top từ - Ham\"), (axes[1], top_spam, \"Top từ - Spam\")]:\n"
        "    ax.barh(table[\"word\"][::-1], table[\"count\"][::-1], color=\"#4C78A8\" if title.endswith(\"Ham\") else \"#F58518\")\n"
        "    ax.set_title(title)\n"
        "    ax.set_xlabel(\"Tần suất\")\n"
        "fig.tight_layout()\n"
        "fig.savefig(FIGURE_DIR / \"top_tokens_by_label.png\", dpi=150)\n"
        "plt.show()\n"
        "\n"
        "top_tokens"
    ),
    nbf.v4.new_markdown_cell("## 6. Lưu mẫu đại diện"),
    nbf.v4.new_code_cell(
        "columns = [\"Unnamed: 0\", \"label\", \"label_num\", \"text\", \"char_count\", \"word_count\"]\n"
        "samples = pd.concat([\n"
        "    df.loc[df[\"label\"] == label, columns].head(3)\n"
        "    for label in [\"ham\", \"spam\"]\n"
        "], ignore_index=True)\n"
        "samples.to_csv(OUTPUT_DIR / \"spam_mails_samples.csv\", index=False)\n"
        "samples"
    ),
    nbf.v4.new_markdown_cell(
        "## Kết luận ban đầu\n\n"
        "- Bộ dữ liệu có 5.171 bản ghi; nhãn `ham` chiếm phần lớn.\n"
        "- Không có giá trị thiếu và nhãn số nhất quán với nhãn chữ.\n"
        "- Có một số bản ghi trùng nội dung; cần xem xét loại trùng trước khi train để tránh rò rỉ dữ liệu.\n"
        "- Các thống kê độ dài và top tokens đã được lưu trong `data/processed/` cùng biểu đồ trong `data/processed/figures/`."
    ),
]

nb["cells"] = cells
NOTEBOOK_PATH.parent.mkdir(parents=True, exist_ok=True)
with NOTEBOOK_PATH.open("w", encoding="utf-8") as handle:
    nbf.write(nb, handle)

print(NOTEBOOK_PATH)
