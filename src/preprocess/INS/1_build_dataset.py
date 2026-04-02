import pandas as pd
import math
from tqdm import tqdm
from sklearn.model_selection import train_test_split
import re
import json
import os
from pathlib import Path

#处理索引表
def text2pkl(txt, path):

    txt.to_pickle(path)

def process_meta_data(json_path, path):

    meta_data = pd.read_pickle(path)
    print(meta_data)
    #all_pic_name_list = meta_data[4] 
    #all_user_data_json = meta_data[3]
    #all_user_name_list = meta_data[1] 


    # 提取各列数据 - 需要先拆分制表符分隔的字符串
    # meta_data只有一列，包含完整的制表符分隔字符串，需要先拆分
    all_pic_name_list = []      # 图片文件名列表
    all_user_data_json = []     # 用户数据JSON文件路径
    all_user_name_list = []     # 用户名列表
    
    # 遍历每一行，拆分制表符分隔的数据
    for i in range(len(meta_data)):
        row_data = meta_data.iloc[i, 0]  # 获取第一列的数据（制表符分隔的字符串）
        parts = row_data.split('\t')     # 按制表符拆分
        
        all_user_name_list.append(parts[0])           # 用户名
        all_user_data_json.append(parts[1])           # JSON文件名
        all_pic_name_list.append(parts[2])            # 图片文件名列表（字符串形式）

    image_id_list = []
    text_list = []
    comment_num_list = []
    label_list = []
    user_id_list = []
    taken_timestamp_list = []
    user_name_list = []

    for i in tqdm(range(len(meta_data))):

        if i % 20 != 0:

            continue
        user_name = all_user_name_list[i]

        user_data_json_path = user_name+"-"+all_user_data_json[i]

        pic_name_list = eval(all_pic_name_list[i])

        

        with open(os.path.join(r"/sda/home/temp/XXXX/SKAPP-main/datasets/raw_dataset/INSTAGRAM/Infos-sample", user_data_json_path), 'r',
                  encoding='UTF-8') as json_file:

            user_data = json.load(json_file)

            label = user_data["edge_media_preview_like"]["count"]
            label = math.log2(label + 1)
            edge_media_to_caption = user_data["edge_media_to_caption"]["edges"]

            if len(edge_media_to_caption) != 0:
                caption = edge_media_to_caption[0]["node"]["text"]
            else:
                caption = ""

            if "edge_media_to_comment" in user_data and "count" in user_data["edge_media_to_comment"]:
                comment_num = user_data["edge_media_to_comment"]["count"]
            else:
                comment_num = 0  

            user_id = user_data["owner"]["id"]

            taken_at_timestamp = user_data["taken_at_timestamp"]

        for pic_name in pic_name_list:

            image_id_list.append(pic_name)

            label_list.append(label)

            text_list.append(caption)

            comment_num_list.append(comment_num)

            user_id_list.append(user_id)

            taken_timestamp_list.append(taken_at_timestamp)

            user_name_list.append(user_name)


    data = {

        "image_id": image_id_list,
        "text": text_list,
        "comment_num": comment_num_list,
        "label": label_list,
        "user_id": user_id_list,
        "taken_timestamp": taken_timestamp_list,
        "user_name": user_name_list

    }

    data_frame = pd.DataFrame(data)
    data_frame.to_pickle(path)
    print(f"一共保存 {len(data_frame)} 条记录")


if __name__ == "__main__":
    dataset_path = Path("")
    path = r"datasets/INS/datasett.pkl"
    # origin_data_path = r"datasets/origin_dataset/INS"

    txt = pd.read_csv("/sda/home/temp/XXXXX/SKAPP-main/datasets/raw_dataset/INSTAGRAM/user-info-image.txt")
    json_path = r"/sda/home/temp/XXXX/SKAPP-main/datasets/raw_dataset/INSTAGRAM/Infos-sample"

    text2pkl(txt, path)
    dataset = process_meta_data(json_path, path)#创建dataset.pkl【里面有图片id、文本、用户id、评论数、点赞数、用户id、发布时间、用户名】
    print('Process meta data done!')







