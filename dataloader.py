from torch.utils.data import Dataset, DataLoader, random_split
import os
import sentencepiece as spm
import torch

class TranslationDataset(Dataset):
    def __init__(self, src_file, tgt_file, src_sp_model_path, tgt_sp_model_path, max_seq_len):
        """
        文本数据集类（支持翻译任务）
        
        参数:
        - src_file: 源语言文本文件路径（每行一个句子）
        - tgt_file: 目标语言文本文件路径（每行一个句子）
        - src_sp_model_path: 源语言SentencePiece模型路径
        - tgt_sp_model_path: 目标语言SentencePiece模型路径
        - max_seq_len: 最大序列长度（包括特殊标记）
        """
        # 检查文件是否存在
        if not os.path.exists(src_file):
            raise FileNotFoundError(f"源语言文件不存在: {src_file}")
        if not os.path.exists(tgt_file):
            raise FileNotFoundError(f"目标语言文件不存在: {tgt_file}")
        
        # 从文件加载文本
        with open(src_file, 'r', encoding='utf-8') as f:
            self.src_texts = [line.strip() for line in f if line.strip()]
        
        with open(tgt_file, 'r', encoding='utf-8') as f:
            self.tgt_texts = [line.strip() for line in f if line.strip()]
        
        # 检查文本行数是否匹配
        if len(self.src_texts) != len(self.tgt_texts):
            min_len = min(len(self.src_texts), len(self.tgt_texts))
            self.src_texts = self.src_texts[:min_len]
            self.tgt_texts = self.tgt_texts[:min_len]
            print(f"警告: 源语言({len(self.src_texts)})和目标语言({len(self.tgt_texts)})行数不匹配，已截断为{min_len}行")
        
        self.max_seq_len = max_seq_len
        
        # 加载SentencePiece模型
        self.src_sp = spm.SentencePieceProcessor()
        self.src_sp.load(src_sp_model_path)
        
        self.tgt_sp = spm.SentencePieceProcessor()
        self.tgt_sp.load(tgt_sp_model_path)
        
        # 获取特殊标记ID
        self.pad_id = self.tgt_sp.pad_id()  # 0
        self.unk_id = self.tgt_sp.unk_id()  # 1
        self.sos_id = self.tgt_sp.bos_id()  # 2
        self.eos_id = self.tgt_sp.eos_id()  # 3
        
    def __len__(self):
        return len(self.src_texts)
    
    def __getitem__(self, idx):
        # 处理源语言文本
        src_text = self.src_texts[idx]
        src_ids = self.src_sp.encode_as_ids(src_text)
        
        # 截断或填充源序列
        if len(src_ids) > self.max_seq_len:
            src_ids = src_ids[:self.max_seq_len]
        else:
            src_ids = src_ids + [self.pad_id] * (self.max_seq_len - len(src_ids))
        
        # 处理目标语言文本（添加SOS和EOS标记）
        tgt_text = self.tgt_texts[idx]
        tgt_ids = self.tgt_sp.encode_as_ids(tgt_text)
        
        # 添加SOS和EOS标记
        tgt_ids = [self.sos_id] + tgt_ids + [self.eos_id]
        
        # 截断或填充目标序列
        if len(tgt_ids) > self.max_seq_len:
            tgt_ids = tgt_ids[:self.max_seq_len-1] + [self.tgt_sp.eos_id()]
        else:
            tgt_ids = tgt_ids + [self.pad_id] * (self.max_seq_len - len(tgt_ids))
        
        return  {
            'src': torch.tensor(src_ids, dtype=torch.long),
            'tgt': torch.tensor(tgt_ids, dtype=torch.long)
        }
        

def get_train_val_dataloaders(
    src_file, 
    tgt_file, 
    src_sp_model_path, 
    tgt_sp_model_path, 
    max_seq_len,
    batch_size=32,
    val_ratio=0.2,
    shuffle=True,
    num_workers=4,
):
    
    """
    创建训练和验证数据加载器
    
    参数:
    - src_file: 源语言文本文件路径
    - tgt_file: 目标语言文本文件路径
    - src_sp_model_path: 源语言SentencePiece模型路径
    - tgt_sp_model_path: 目标语言SentencePiece模型路径
    - max_seq_len: 最大序列长度
    - batch_size: 批大小
    - val_ratio: 验证集比例 (0.0-1.0)
    - shuffle: 是否打乱数据
    - num_workers: 数据加载线程数
    - seed: 随机种子
    
    返回:
    - train_loader: 训练数据加载器
    - val_loader: 验证数据加载器
    - dataset: 完整数据集对象
    """

    # 创建完整数据集
    full_dataset = TranslationDataset(
    src_file=src_file,
    tgt_file=tgt_file,
    src_sp_model_path=src_sp_model_path,
    tgt_sp_model_path=tgt_sp_model_path,
    max_seq_len=max_seq_len
    )

    # 计算训练集和验证集大小
    dataset_size = len(full_dataset)
    val_size = int(val_ratio * dataset_size)
    train_size = dataset_size - val_size
    
    # 划分训练集和验证集
    train_subset, val_subset = random_split(
        full_dataset, 
        [train_size, val_size],
    )
    
    # 创建数据加载器
    train_loader = DataLoader(
        train_subset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=True,  # 加速GPU传输
    )
    
    val_loader = DataLoader(
        val_subset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
    )
    
    print(f"数据集大小: {dataset_size} 样本")
    print(f"训练集大小: {len(train_subset)} 样本 ({train_size/dataset_size:.1%})")
    print(f"验证集大小: {len(val_subset)} 样本 ({val_size/dataset_size:.1%})")
    print(f"批次大小: {batch_size}, 训练批次数: {len(train_loader)}, 验证批次数: {len(val_loader)}")
    
    return train_loader, val_loader