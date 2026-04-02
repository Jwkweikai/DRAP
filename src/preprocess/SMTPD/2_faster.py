import os
import pickle
import numpy as np
import pandas as pd
from tqdm import tqdm
import torch
from angle_emb import AnglE
import spacy

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
TEXT_BATCH_SIZE = 128


def merged_text_create_and_to_vec(meta_file_path: str, text_batch_size: int = TEXT_BATCH_SIZE):
    model_name = "SeanLee97/angle-bert-base-uncased-nli-en-v1"
    print("加载 AnglE 文本编码模型...")
    angel = AnglE.from_pretrained(model_name, pooling_strategy='cls_avg').to(DEVICE)

    meta_data = pd.read_pickle(meta_file_path)
    text_list = meta_data["text"].tolist()
    image_to_text_list = meta_data["image_to_text"].tolist()

    merged_texts = []
    for t, imt in zip(text_list, image_to_text_list):
        if imt is None:
            imt = ""
        merged_texts.append((t or "") + (imt or ""))

    merged_text_vecs = []
    for i in tqdm(range(0, len(merged_texts), text_batch_size), desc="AnglE text batches"):
        batch = merged_texts[i:i + text_batch_size]
        with torch.no_grad():
            vecs = angel.encode(batch, to_numpy=True)
        for v in vecs:
            merged_text_vecs.append(v.astype(np.float32))

    meta_data["merged_text"] = merged_texts
    meta_data["merged_text_vec"] = merged_text_vecs
    meta_data.to_pickle(meta_file_path)
    print("merged_text_create_and_to_vec done.")
    return 0


def merged_text2nouns2verb2adj(meta_file_path: str):
    print("加载 spaCy en_core_web_sm（CPU）...")
    nlp = spacy.load("en_core_web_sm")

    meta_data = pd.read_pickle(meta_file_path)
    merged_texts = meta_data["merged_text"].tolist()

    n_nouns, n_verbs, n_adjectives = [], [], []
    for text in tqdm(merged_texts, desc="spaCy POS"):
        if not text:
            n_nouns.append([])
            n_verbs.append([])
            n_adjectives.append([])
            continue
        doc = nlp(text)
        nouns = [t.text for t in doc if t.pos_ == "NOUN"]
        verbs = [t.text for t in doc if t.pos_ == "VERB"]
        adjectives = [t.text for t in doc if t.pos_ == "ADJ"]
        n_nouns.append(nouns)
        n_verbs.append(verbs)
        n_adjectives.append(adjectives)

    meta_data['nouns'] = n_nouns
    meta_data['verbs'] = n_verbs
    meta_data['adjectives'] = n_adjectives
    meta_data.to_pickle(meta_file_path)
    print("merged_text2nouns2verb2adj done.")
    return 0


if __name__ == "__main__":
    dataset_path = "datasets/SMTPD/dataset.pkl"
    merged_text_create_and_to_vec(dataset_path, text_batch_size=TEXT_BATCH_SIZE)
    merged_text2nouns2verb2adj(dataset_path)
    print("✅ Text encoding & POS extraction done.")
