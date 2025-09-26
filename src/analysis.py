import os
os.environ['NLTK_DATA'] = '/mnt/mydrive/yahan/data-process/.cache'

import nltk
import textstat
import matplotlib.pyplot as plt
import pandas as pd
import argparse
from tqdm import tqdm   # ✅ 新增

# Ensure punkt tokenizer is downloaded
nltk.download('punkt', download_dir='/mnt/mydrive/yahan/data-process/.cache')
nltk.download('punkt_tab', download_dir='/mnt/mydrive/yahan/data-process/.cache')


# Parse arguments
parser = argparse.ArgumentParser()
parser.add_argument(
    "--file",
    type=str,
    default="/mnt/mydrive/yahan/debias/data-process/data/biased_fine_group/race_black_data.txt",   # 默认文件路径
    help="Path to the text file (default: ../data/example.txt)"
)
args = parser.parse_args()
data_file = args.file

# Prepare results folder
results_dir = "../results"
os.makedirs(results_dir, exist_ok=True)

# Read text
with open(data_file, "r", encoding="utf-8") as f:
    text = f.read()

# Sentence tokenization
sentences = nltk.sent_tokenize(text)

# Initialize stats
sentence_lengths_chars = []
sentence_lengths_words = []
readability_scores = []

# ✅ 加 tqdm 包裹
for sent in tqdm(sentences, desc="Processing sentences"):
    sent = sent.strip()
    if not sent:
        continue
    sentence_lengths_chars.append(len(sent))
    sentence_lengths_words.append(len(nltk.word_tokenize(sent)))
    readability_scores.append(textstat.flesch_reading_ease(sent))

num_sentences = len(sentences)

# Summary
summary = {
    "Total sentences": num_sentences,
    "Average length (chars)": sum(sentence_lengths_chars)/num_sentences,
    "Average length (words)": sum(sentence_lengths_words)/num_sentences,
    "Average readability": sum(readability_scores)/num_sentences
}

print("===== Sentence Statistics =====")
for k, v in summary.items():
    print(f"{k}: {v:.2f}" if isinstance(v, float) else f"{k}: {v}")

# Save summary as CSV
df_summary = pd.DataFrame([summary])
csv_name = os.path.join(results_dir, "text-summary.csv")
df_summary.to_csv(csv_name, index=False)
print(f"Summary saved to {csv_name}")

# Plot histogram
plt.hist(sentence_lengths_words, bins=30, color='skyblue', edgecolor='black')
plt.title("Sentence Length Distribution (words)")
plt.xlabel("Words per sentence")
plt.ylabel("Number of sentences")
hist_path = os.path.join(results_dir, "sentence-length-hist.png")
plt.savefig(hist_path)
plt.show()
print(f"Histogram saved to {hist_path}")
