import torch
from torch import nn
import math
from torch.nn import init
from torchinfo import summary

# 参数初始化函数
def initialize_weights(module):
    if isinstance(module, nn.Linear):
        init.xavier_uniform_(module.weight)
        if module.bias is not None:
            init.zeros_(module.bias)
    elif isinstance(module, nn.Embedding):
        init.normal_(module.weight, mean=0, std=0.02)
    elif isinstance(module, nn.LayerNorm):
        init.ones_(module.weight)
        init.zeros_(module.bias)

class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=5000, dropout=0.1):
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)
        
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0)  # 添加批次维度
        
        self.register_buffer('pe', pe)
        
    def forward(self, x):
        x = x + self.pe[:, :x.size(1), :]
        return self.dropout(x)


class CoupleTransformerModel(nn.Module):
    def __init__(self, src_vocab_size, tgt_vocab_size, embedding_dim, num_heads, num_layers, ffn_dim, dropout, pad_idx):
        super(CoupleTransformerModel, self).__init__()
        
        # 源语言嵌入层
        self.src_embedding = nn.Embedding(
            num_embeddings=src_vocab_size,
            embedding_dim=embedding_dim,
            padding_idx=pad_idx
        )
        
        # 目标语言嵌入层
        self.tgt_embedding = nn.Embedding(
            num_embeddings=tgt_vocab_size,
            embedding_dim=embedding_dim,
            padding_idx=pad_idx
        )
        
        self.pos_encoder = PositionalEncoding(embedding_dim, dropout=dropout)
        
        self.transformer = nn.Transformer(
            d_model=embedding_dim,
            nhead=num_heads,
            num_encoder_layers=num_layers,
            num_decoder_layers=num_layers,
            dim_feedforward=ffn_dim,
            dropout=dropout,
            activation='gelu',
            batch_first=True
        )
        
        self.fc_out = nn.Linear(embedding_dim, tgt_vocab_size)
        self.pad_idx = pad_idx
        self.embedding_dim = embedding_dim
        
        # 应用权重初始化
        self.apply(initialize_weights)
    
    def generate_square_subsequent_mask(self, sz):
        """生成目标序列的后续掩码（防止看到未来信息）"""
        mask = torch.triu(torch.ones(sz, sz, device=self.src_embedding.weight.device), diagonal=1)
        return mask.bool()  # 布尔掩码（True表示需要屏蔽的位置）
    
    def forward(self, src, tgt, tgt_mask=None):
        """
        前向传播
        
        参数:
            src: 源序列 [batch_size, src_seq_len]
            tgt: 目标序列 [batch_size, tgt_seq_len]
            tgt_mask: 目标序列掩码（可选）
            
        返回:
            输出序列 [batch_size, tgt_seq_len, tgt_vocab_size]
        """
        # 嵌入和位置编码
        src_emb = self.src_embedding(src)  # [batch, src_len, emb_dim]
        tgt_emb = self.tgt_embedding(tgt)  # [batch, tgt_len, emb_dim]
        
        src_emb = self.pos_encoder(src_emb)
        tgt_emb = self.pos_encoder(tgt_emb)
        
        # 创建填充掩码（直接从输入序列生成）
        src_key_padding_mask = (src == self.pad_idx)  # [batch, src_len]
        tgt_key_padding_mask = (tgt == self.pad_idx)  # [batch, tgt_len]
        
        # 生成目标序列后续掩码（如未提供）
        if tgt_mask is None:
            tgt_mask = self.generate_square_subsequent_mask(tgt.size(1)).to(tgt.device)
            # 形状: [tgt_len, tgt_len]
             
        # Transformer处理
        output = self.transformer(
            src=src_emb,
            tgt=tgt_emb,
            tgt_mask=tgt_mask,  # 目标序列后续掩码
            src_key_padding_mask=src_key_padding_mask,  # 源序列填充掩码
            tgt_key_padding_mask=tgt_key_padding_mask,  # 目标序列填充掩码
            memory_key_padding_mask=src_key_padding_mask,  # 编码器输出填充掩码
        )
        
        return self.fc_out(output)
    
   

if __name__ == '__main__':
    
    src_vocab_size = 5000
    tgt_vocab_size = 6000
    embedding_dim = 256
    num_heads = 4
    num_layers = 3
    ffn_dim = 1024
    dropout = 0.1
    pad_idx = 0

    # 创建模型
    model = CoupleTransformerModel(
        src_vocab_size, tgt_vocab_size, embedding_dim, 
        num_heads, num_layers, ffn_dim, dropout, pad_idx
    )

    # 模拟输入
    batch_size = 2
    src_seq_len = 10
    tgt_seq_len = 8

    src = torch.randint(0, src_vocab_size, (batch_size, src_seq_len))
    tgt = torch.randint(0, tgt_vocab_size, (batch_size, tgt_seq_len))

    # 前向传播（不提供tgt_mask，使用默认生成）
    output = model(src, tgt)
    print(output.shape)
