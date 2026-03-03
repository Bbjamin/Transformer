import argparse
from torch import nn
import torch
from model import CoupleTransformerModel
from tqdm import tqdm
import matplotlib.pyplot as plt
from torch.optim.lr_scheduler import ReduceLROnPlateau
import numpy as np
from nltk.translate.bleu_score import sentence_bleu, SmoothingFunction
from dataloader import get_train_val_dataloaders
import sentencepiece as spm
import matplotlib.ticker as mticker
import os
    
# BLEU计算函数
def calculate_bleu(model, dataloader, device, pad_idx):
    model.eval()
    bleu_scores = []
    smoothie = SmoothingFunction().method4
    
    with torch.no_grad():
        for batch in dataloader:
            src = batch['src'].to(device)
            tgt = batch['tgt'].to(device)
            
            output = model(src, tgt[:, :-1])
            preds = output.argmax(dim=-1)
            
            for i in range(len(preds)):
                ref = tgt[i, 1:].tolist()
                hyp = preds[i].tolist()
                
                ref = [idx for idx in ref if idx != pad_idx]
                hyp = [idx for idx in hyp if idx != pad_idx]
                
                if len(hyp) > 0:
                    bleu = sentence_bleu([ref], hyp, smoothing_function=smoothie)
                    bleu_scores.append(bleu)
    
    return sum(bleu_scores) / len(bleu_scores) if bleu_scores else 0

def load_spm_vocab_info(model_path):
        """
        从SentencePiece模型文件中加载词表信息和特殊标记ID
        
        参数:
            model_path: SentencePiece模型文件路径 (.model)
            
        返回:
            dict: 包含词表信息的字典，包括:
                - vocab_size: 词表大小
                - pad_id: PAD标记的ID
                - unk_id: UNK标记的ID
                - bos_id: BOS标记的ID（句子开始）
                - eos_id: EOS标记的ID（句子结束）
        """
        # 加载SentencePiece模型
        sp = spm.SentencePieceProcessor()
        sp.load(model_path)
        
        # 获取词表大小
        vocab_size = sp.get_piece_size()
        
        # 获取特殊标记ID
        pad_id = sp.pad_id()          # 通常为0
        unk_id = sp.unk_id()          # 通常为1
        bos_id = sp.bos_id()          # 通常为2
        eos_id = sp.eos_id()          # 通常为3
        
        return {
            "vocab_size": vocab_size,
            "pad_id": pad_id,
            "unk_id": unk_id,
            "bos_id": bos_id,
            "eos_id": eos_id
        }

# 训练函数
def train(model, num_epochs, train_loader, val_loader, model_save_path, pad_idx, patience, lr, pretrained_path=None):
    """
    训练模型函数，支持加载预训练权重
    
    参数:
        model: 模型实例
        num_epochs: 总训练轮数
        train_loader: 训练数据加载器
        val_loader: 验证数据加载器
        model_save_path: 模型保存路径
        pad_idx: 填充标记索引
        patience: 早停耐心值
        lr: 学习率
        pretrained_path: 预训练权重文件路径 (可选)
    """
    
    if pretrained_path and os.path.exists(pretrained_path):
        print(f"📥 加载预训练权重: {pretrained_path}")
        checkpoint = torch.load(pretrained_path, map_location=device)
        model.load_state_dict(checkpoint)
        
    # 优化器和损失函数
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, betas=(0.9, 0.98), eps=1e-9)
    criterion = nn.CrossEntropyLoss(ignore_index=pad_idx)
    
    scheduler = ReduceLROnPlateau(
        optimizer, 
        mode='min',          # 监控验证损失最小化
        factor=0.5,          # 学习率衰减因子
        patience=2,           # 等待2个epoch无改善后调整
        min_lr=1e-6           # 最小学习率阈值
    )
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu') 
    model.to(device)
    
    train_losses = []
    val_losses = []
    bleu_scores = []
    
    best_val_loss = float('inf')
    no_improve_count = 0

    for epoch in range(num_epochs):
        # 训练阶段
        model.train()
        total_train_loss = 0
        progress_bar = tqdm(
            train_loader,
            total=len(train_loader),
            desc=f'Epoch {epoch+1}/{num_epochs}',
            leave=False,
            unit='batch'
        )

        for batch_idx, batch in enumerate(progress_bar):
            src = batch['src'].to(device)
            tgt = batch['tgt'].to(device)

            tgt_input = tgt[:, :-1]
            tgt_output = tgt[:, 1:]

            optimizer.zero_grad()
            output = model(
                src=src, 
                tgt=tgt_input,
            )
            
            loss = criterion(
                output.reshape(-1, output.shape[-1]),
                tgt_output.reshape(-1)
            )

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            current_lr = optimizer.param_groups[0]['lr']

            total_train_loss += loss.item()
            progress_bar.set_postfix({
                'batch_loss': f'{loss.item():.4f}',
                'avg_loss': f'{total_train_loss/(batch_idx+1):.4f}',
                'lr': f'{current_lr:.2e}'
            })

        # 验证阶段
        model.eval()
        total_val_loss = 0
        with torch.no_grad():
            for batch in tqdm(val_loader, desc=f"Epoch {epoch+1}/{num_epochs} [验证]"):
                src = batch['src'].to(device)
                tgt = batch['tgt'].to(device)
                tgt_input = tgt[:, :-1]
                tgt_output = tgt[:, 1:]

                output = model(src, tgt_input)
                loss = criterion(output.reshape(-1, output.shape[-1]), tgt_output.reshape(-1))
                total_val_loss += loss.item()

        # 计算指标
        avg_train_loss = total_train_loss / len(train_loader)
        avg_val_loss = total_val_loss / len(val_loader)
        train_losses.append(avg_train_loss)
        val_losses.append(avg_val_loss)
       
        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            no_improve_count = 0
            torch.save(model.state_dict(), model_save_path)
            print(f"✅ 保存最佳模型（验证损失: {best_val_loss:.4f}）")
        else:
            no_improve_count += 1
            print(f"⚠️ 验证损失未改善 ({no_improve_count}/{patience} 轮)")
        
        # 计算BLEU
        bleu_score = calculate_bleu(model, val_loader, device, pad_idx)
        bleu_scores.append(bleu_score)  # 保存每轮val的BLEU
        print(f"验证BLEU分数: {bleu_score:.4f}")
                
        print(f"\nEpoch {epoch+1} 结果:")
        print(f"训练损失: {avg_train_loss:.4f} | 验证损失: {avg_val_loss:.4f}")
        print(f"当前学习率: {optimizer.param_groups[0]['lr']:.6f}\n")
        
        # ========== 早停判断 ==========
        if no_improve_count >= patience:
            print(f"🛑 早停触发！共训练 {epoch+1} 轮")
            break
        
        # ========== 学习率调整 ==========
        scheduler.step(avg_val_loss)

    
    return train_losses, val_losses, bleu_scores
        
# 绘图函数
def plot_metrics(train_losses, val_losses, bleu_scores, num_epochs, save_path="training_metrics.png"):
    """
    绘制训练损失、验证损失和BLEU分数曲线
    
    参数:
    train_losses -- 每轮训练损失列表
    val_losses -- 每轮验证损失列表
    bleu_scores -- 每轮BLEU分数列表
    num_epochs -- 总训练轮数
    save_path -- 图片保存路径
    """
    # 创建带双坐标轴的图形
    fig, ax1 = plt.subplots(figsize=(12, 8))
    
    # 设置X轴为轮次
    epochs = range(1, len(train_losses) + 1)
    
    # 绘制损失曲线 (主坐标轴)
    ax1.plot(epochs, train_losses, 'b-', linewidth=2, label='训练损失')
    ax1.plot(epochs, val_losses, 'r-', linewidth=2, label='验证损失')
    
    # 标记最佳模型点
    best_epoch = np.argmin(val_losses) + 1
    best_val_loss = min(val_losses)
    ax1.scatter(best_epoch, best_val_loss, s=120, c='green', zorder=5, 
                edgecolors='black', label=f'最佳模型 (轮次 {best_epoch})')
    
    # 设置主坐标轴标签
    ax1.set_xlabel('训练轮次', fontsize=12)
    ax1.set_ylabel('损失值', fontsize=12, color='b')
    ax1.tick_params(axis='y', labelcolor='b')
    ax1.grid(True, linestyle='--', alpha=0.7)
    ax1.set_title(f'训练过程指标 (共{num_epochs}轮)', fontsize=14, fontweight='bold')
    
    # 创建次坐标轴用于BLEU分数
    ax2 = ax1.twinx()
    ax2.plot(epochs, bleu_scores, 'g--', linewidth=2, marker='o', markersize=5, label='BLEU分数')
    
    # 标记最佳BLEU点
    best_bleu_epoch = np.argmax(bleu_scores) + 1
    best_bleu_score = max(bleu_scores)
    ax2.scatter(best_bleu_epoch, best_bleu_score, s=120, c='purple', zorder=5, 
                edgecolors='black', label=f'最佳BLEU (轮次 {best_bleu_epoch})')
    
    # 设置次坐标轴标签
    ax2.set_ylabel('BLEU分数', fontsize=12, color='g')
    ax2.tick_params(axis='y', labelcolor='g')
    ax2.set_ylim(0, max(bleu_scores) * 1.1 if max(bleu_scores) > 0 else 1.0)
    
    # 添加图例
    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc='upper center', 
              bbox_to_anchor=(0.5, -0.15), ncol=3, fontsize=10)
    
    # 添加网格和布局调整
    ax1.xaxis.set_major_locator(mticker.MaxNLocator(integer=True))
    plt.tight_layout()
    
    # 添加注释
    plt.annotate(f'最佳验证损失: {best_val_loss:.4f}', 
                 xy=(best_epoch, best_val_loss), 
                 xytext=(best_epoch+1, best_val_loss*0.8),
                 arrowprops=dict(facecolor='black', shrink=0.05, width=1.5, headwidth=8),
                 fontsize=10)
    
    plt.annotate(f'最佳BLEU分数: {best_bleu_score:.4f}', 
                 xy=(best_bleu_epoch, best_bleu_score), 
                 xytext=(best_bleu_epoch+1, best_bleu_score*0.8),
                 arrowprops=dict(facecolor='black', shrink=0.05, width=1.5, headwidth=8),
                 fontsize=10)
    
    # 保存和显示
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"📈 训练指标图表已保存至: {save_path}")
    
def main():
    parser = argparse.ArgumentParser(description='Transformer Training for Machine Translation')
    
    # 模型参数
    parser.add_argument('--d_model', type=int, default=512, help='Model dimension')
    parser.add_argument('--nheads', type=int, default=8, help='Number of attention heads')
    parser.add_argument('--num_layers', type=int, default=6, help='Number of encoder/decoder layers')
    parser.add_argument('--dropout', type=float, default=0.1, help='Dropout rate')
    parser.add_argument('--max_len', type=int, default=128, help='Maximum sequence length')
    parser.add_argument('--ffn_dim', type=int, default=2048, help='dim_feedforward')
        
    # 训练参数 - 确保包含所有需要的参数
    parser.add_argument('--batch_size', type=int, default=32, help='Batch size')
    parser.add_argument('--lr', type=float, default=0.0001, help='Learning rate')
    parser.add_argument('--num_epochs', type=int, default=20, help='Number of training epochs')
    parser.add_argument('--patience', type=int, default=3, help='Early stopping patience') 
    parser.add_argument('--model_save_path', type=str, default="best_model.pth", help='Path to save best model')
    
    # 数据路径
    parser.add_argument('--src_vocab', type=str, default="data/train/spm_model_train_src.vocab", help='Source vocabulary file path')
    parser.add_argument('--tgt_vocab', type=str, default="data/train/spm_model_train_tgt.vocab", help='Target vocabulary file path')
    parser.add_argument('--train_src', type=str, default=r"data\train\in.txt", help='Training source file path')
    parser.add_argument('--train_tgt', type=str, default=r"data\train\out.txt", help='Training target file path')
    parser.add_argument('--src_sp_model', type=str, default=r"data\train\spm_model_train_src.model", help='Source SentencePiece model path')
    parser.add_argument('--tgt_sp_model', type=str, default=r"data\train\spm_model_train_tgt.model", help='Target SentencePiece model path')
    parser.add_argument('--pretrained_path', type=str, default=r'weights\best_model.pth', help='Pre-trained weights file path')
    
    # 其他参数
    parser.add_argument('--val_split', type=float, default=0.2, help='Validation split ratio')
    parser.add_argument('--shuffle', action='store_true', help='Shuffle data during training')
    parser.add_argument('--num_workers', type=int, default=4, help='Number of data loading workers')
    
    args = parser.parse_args()
    
    # 加载词表大小
    
    
    src_vocab_info = load_spm_vocab_info(args.src_sp_model)
    tgt_vocab_info = load_spm_vocab_info(args.tgt_sp_model)
    print(f"src_vocab_size:{src_vocab_info['vocab_size']}, tgt_vocab_size:{tgt_vocab_info['vocab_size']}")
    
    # 初始化模型
    model = CoupleTransformerModel(
        src_vocab_size=src_vocab_info['vocab_size'],
        tgt_vocab_size=tgt_vocab_info['vocab_size'],
        embedding_dim=args.d_model,
        num_heads=args.nheads,
        num_layers=args.num_layers,
        ffn_dim=args.ffn_dim,
        dropout=args.dropout,
        pad_idx=src_vocab_info['pad_id']
    )
    
    train_loader, val_loader=get_train_val_dataloaders(
    src_file=args.train_src, 
    tgt_file=args.train_tgt, 
    src_sp_model_path=args.src_sp_model, 
    tgt_sp_model_path=args.tgt_sp_model, 
    max_seq_len=args.max_len,
    batch_size=args.batch_size,
    val_ratio=args.val_split,
    shuffle=True,
    num_workers=4,
    )
  
    # 开始训练 - 传入patience参数
    train_losses, val_losses, bleu_scores = train(
        model=model,
        num_epochs=args.num_epochs,
        train_loader=train_loader,
        val_loader=val_loader,
        model_save_path=args.model_save_path,
        pad_idx=src_vocab_info['pad_id'],
        patience=args.patience,
        lr=args.lr
    )
    
    plot_metrics(
        train_losses=train_losses,
        val_losses=val_losses,
        bleu_scores=bleu_scores
    )
    

if __name__ == '__main__':
    main()