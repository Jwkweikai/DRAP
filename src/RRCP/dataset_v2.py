import torch.utils.data
import pandas as pd


def custom_collate_fn(batch):
    # 核心修改1：解包时包含最后新增的image_id
    mean_pooling_vec, merge_text_vec, retrieved_visual_feature_embedding_cls, \
        retrieved_textual_feature_embedding, retrieved_label_list, label, image_id = zip(*batch)

    # 核心修改2：返回时保留所有原有tensor，最后追加image_id（字符串类型，不转tensor）
    return torch.tensor(mean_pooling_vec, dtype=torch.float32),\
            torch.tensor(merge_text_vec, dtype=torch.float32),\
            torch.tensor(retrieved_visual_feature_embedding_cls, dtype=torch.float32),\
            torch.tensor(retrieved_textual_feature_embedding, dtype=torch.float32),\
            torch.tensor(retrieved_label_list, dtype=torch.float32),\
            torch.tensor(label, dtype=torch.float32).unsqueeze(-1),\
            image_id  # 新增：返回image_id，保持和样本的一一对应


class MyData(torch.utils.data.Dataset):

    def __init__(self, retrieval_num, path):
        super().__init__()

        self.path = path
        self.retrieval_num = retrieval_num
        self.dataframe = pd.read_pickle(path)
        self.label = self.dataframe['label']
        self.mean_pooling_vec = self.dataframe['mean_pooling_vec']
        self.merge_text_vec = self.dataframe['merged_text_vec']
        self.retrieval_visual_feature_embedding_cls = self.dataframe['retrieved_visual_feature_embedding_cls']
        self.retrieval_textual_feature_embedding = self.dataframe['retrieved_textual_feature_embedding']
        self.retrieval_label_list = self.dataframe['retrieved_label_list']
        # 核心修改3：读取image_id并标准化（去空格、转字符串，避免格式问题）
        self.image_ids = self.dataframe['image_id'].astype(str).str.strip()

    def __getitem__(self, item):
        retrieval_num = int(self.retrieval_num)
        label = self.label[item]
        mean_pooling_vec = self.mean_pooling_vec[item]
        merge_text_vec = self.merge_text_vec[item]
        retrieved_visual_feature_embedding_cls = self.retrieval_visual_feature_embedding_cls[item]
        retrieved_textual_feature_embedding = self.retrieval_textual_feature_embedding[item]
        retrieved_label_list = self.retrieval_label_list[item]
        # 核心修改4：获取当前样本的image_id
        image_id = self.image_ids[item]

        # 核心修改5：最后追加返回image_id（不改变原有返回顺序，仅新增）
        return mean_pooling_vec, merge_text_vec, retrieved_visual_feature_embedding_cls, \
               retrieved_textual_feature_embedding, retrieved_label_list, label, image_id

    def __len__(self):
        return len(self.dataframe)