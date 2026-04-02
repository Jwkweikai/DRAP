"""
@author: ZYF
@software: PyCharm
@file: preprocess.py
@time: 2024/4/25 16:14
"""
import os

import pandas as pd
from transformers import BlipProcessor, BlipForConditionalGeneration
from transformers import BartTokenizer, BartModel
from transformers import ViTImageProcessor, ViTModel
from tqdm import tqdm
from PIL import Image
import torch
from PIL import Image
import pickle
import pandas as pd

from angle_emb import AnglE

import spacy

    
#加载BLIP模型，用于生成图像描述[image_to_text]
def image2text(meta_file_path, image_path):
    
    def loading_model():
        model_name = "Salesforce/blip-image-captioning-large"
        processor = BlipProcessor.from_pretrained(model_name)
        model = BlipForConditionalGeneration.from_pretrained(model_name).to("cuda:1")
        return processor, model
    
    def convert_image_to_text(processor, model, image_path):
        raw_image = Image.open(image_path).convert('RGB')             #拿图片
        inputs = processor(raw_image, return_tensors="pt").to("cuda:1") #图片→张量
        out = model.generate(**inputs)                                #得到描述文本
        text = processor.decode(out[0], skip_special_tokens=True)     #描述文本张量→文本
        return text

    processor_text, model_text = loading_model()

    meta_data = pd.read_pickle(meta_file_path)

    pic_name_list = meta_data["image_id"]
    pic_user_list = meta_data["user_name"]

    image_to_text_list = []
 

    for i in tqdm(range(len(pic_name_list))):

        current_id = pic_name_list[i]
        user = pic_user_list[i]

        path = os.path.join(image_path,f"{user}-{current_id}")
        

        if not os.path.exists(path):

            text = "0"
            print("未找到图片")

        else :

            text = convert_image_to_text(processor_text, model_text, path)

        image_to_text_list.append(text)


    meta_data['image_to_text'] = image_to_text_list

    meta_data.to_pickle(meta_file_path)

    return 0


#用VIT模型对图像进行特征提取【mean_pooling_vec】 【cls_vec】
def image2vec(meta_file_path, image_path):
    def load_VIT_model():
        model_name = "google/vit-base-patch16-224-in21k"
        processor = ViTImageProcessor.from_pretrained(model_name)
        model = ViTModel.from_pretrained(model_name).to("cuda:1")
        return processor, model

    def image_to_embedding(processor, model, image_path):
        image = Image.open(image_path).convert('RGB')
        inputs = processor(images=image, return_tensors="pt").to("cuda:1")

        with torch.no_grad():
            outputs = model(**inputs)   #输出：【第一维：样本个数，第二维:CLS+197个PATCH，第三维：每个特征向量768维】
        cls_output = outputs.last_hidden_state[:, 0, :]       #提取CLS标记的特征向量【VIT输出整张图片语义摘要】
        mean_pooling_output = torch.mean(outputs.last_hidden_state, dim=1) #平均池化特征（求平均值）【融合所有位置特征的全局特征向量（包括CLS）】

        return mean_pooling_output, cls_output

    meta_data = pd.read_pickle(meta_file_path)

    pic_name_list = meta_data["image_id"]
    pic_user_list = meta_data["user_name"]

    processor_vec, model_vec = load_VIT_model()

    mean_pooling_vec_list = []

    cls_vec_list = []

    batch_size = 1000  # 设置批量大小

    for i in tqdm(range(0, len(pic_name_list), batch_size)):

        batch_paths = pic_name_list[i:i+batch_size]
        batch_users = pic_user_list[i:i+batch_size]

        for path, user in zip(batch_paths, batch_users):
            current_path = os.path.join(image_path, f"{user}-{path}")

            if not os.path.exists(current_path):
                mean_pooling_output = torch.zeros(1, 768).to("cuda:1")
                cls_output = torch.zeros(1, 768).to("cuda:1")
            else:
                mean_pooling_output, cls_output = image_to_embedding(processor_vec, model_vec, current_path)

            mean_pooling_output = mean_pooling_output.tolist() #转换成 Python 原生列表（list）

            cls_output = cls_output.tolist()

            mean_pooling_vec_list.append(mean_pooling_output)
            cls_vec_list.append(cls_output)

            del mean_pooling_output
            del cls_output

    meta_data['mean_pooling_vec'] = mean_pooling_vec_list

    meta_data['cls_vec'] = cls_vec_list

    meta_data.to_pickle(meta_file_path)

    return 0

#拼接文本和图像转文本【merged_text】，用一个基于 BERT-base 的句向量模型，将其转化为语义向量【merged_text_vec】
def merged_text_create_and_to_vec(meta_file_path):
    def load_bert_model():
        model_name = "SeanLee97/angle-bert-base-uncased-nli-en-v1"
        angel = AnglE.from_pretrained(model_name, pooling_strategy='cls_avg').cuda(1)
        return angel

    meta_data = pd.read_pickle(meta_file_path)

    text_list = meta_data["text"]

    image_to_text_list = meta_data["image_to_text"]

    merged_text_list = []

    merged_text_vec_list = []

    angel = load_bert_model()

    for i in tqdm(range(len(text_list))):

        merged_text = text_list[i] + image_to_text_list[i]

        merged_text_list.append(merged_text)

        text_to_embedding_result = angel.encode(merged_text, to_numpy=True)

        merged_text_vec_list.append(text_to_embedding_result.tolist())


    meta_data['merged_text'] = merged_text_list

    meta_data['merged_text_vec'] = merged_text_vec_list

    meta_data.to_pickle(meta_file_path)

    return 0

#用spaCy 的英文自然语言处理模型提取【nouns】【verbs】【adjectives】
def merged_text2nouns2verb2adj(meta_file_path):

    nlp = spacy.load("en_core_web_sm")

    n_nouns = []
    n_verbs = []
    n_adjectives = []

    meta_data = pd.read_pickle(meta_file_path)

    merged_text_list = meta_data["merged_text"]

    for i in tqdm(range(len(merged_text_list))):

        merged_text = merged_text_list[i]

        doc = nlp(merged_text)

        nouns = [token.text for token in doc if token.pos_ == "NOUN"]
        verbs = [token.text for token in doc if token.pos_ == "VERB"]
        adjectives = [token.text for token in doc if token.pos_ == "ADJ"]

        n_nouns.append(nouns)
        n_verbs.append(verbs)
        n_adjectives.append(adjectives)

    meta_data['nouns'] = n_nouns

    meta_data['verbs'] = n_verbs

    meta_data['adjectives'] = n_adjectives

    meta_data.to_pickle(meta_file_path)

    return 0

if __name__ == '__main__':

    image_path = r'/sda/home/temp/XXX/SKAPP-main/datasets/raw_dataset/INSTAGRAM/Images-sample'
    dataset_path = r"datasets/INS/dataset.pkl"

    image2text(dataset_path, image_path)#加载BLIP模型，用于生成图像描述【image_to_text】
    print("image2text done")
    image2vec(dataset_path, image_path)#用VIT模型对图像进行特征提取【mean_pooling_vec】 【cls_vec】
    print("image2vec done")
    merged_text_create_and_to_vec(dataset_path)#拼接文本和图像转文本【merged_text】，用一个基于 BERT-base 的句向量模型，将其转化为语义向量【merged_text_vec】
    print("merged_text_create_and_to_vec done")
    merged_text2nouns2verb2adj(dataset_path)#用spaCy 的英文自然语言处理模型提取【nouns】【verbs】【adjectives】
    print("merged_text2nouns2verb2adj done")






