from model import CoupleTransformerModel
import argparse
import torch
import sentencepiece as spm

def predict_couplet_with_sp(
    model, 
    src_text, 
    sp_source,          # 源语言SentencePiece模型
    sp_target,          # 目标语言SentencePiece模型
    bos_idx,            # 起始符索引
    eos_idx,            # 结束符索引
    pad_idx,            # 填充符索引
    max_len=128, 
    device='cuda',
    verbose=False,       # 是否打印调试信息
    top_p=0.9,           # Top-p采样参数 (0.0-1.0)
    temperature=1.0      # 温度参数 (0.5-1.5)
):
    """
    使用训练好的模型和SentencePiece进行端到端预测（使用Top-p采样）
    
    参数:
        model: 训练好的CoupleTransformerModel模型
        src_text: 上联文本 (字符串)
        sp_source: 源语言SentencePiece处理器
        sp_target: 目标语言SentencePiece处理器
        bos_idx: 起始符索引
        eos_idx: 结束符索引
        pad_idx: 填充符索引
        max_len: 生成的最大长度
        device: 使用的设备 (cuda/cpu)
        verbose: 是否打印中间信息
        top_p: Top-p采样参数 (0.0-1.0)，值越大越多样 (推荐0.8-0.95)
        temperature: 温度参数 (0.5-1.5)，值越大越随机 (推荐0.7-1.2)
        
    返回:
        generated_text: 生成的下联文本 (字符串)
    """
    model.eval()
    with torch.no_grad():
        # 使用SentencePiece编码源文本
        src_tokens = sp_source.encode_as_ids(src_text)
        if verbose:
            print(f"源文本: {src_text}")
            print(f"源Token IDs: {src_tokens}")
            print(f"源Tokens: {sp_source.encode_as_pieces(src_text)}")
        
        # 转换为张量并添加批次维度
        src_tensor = torch.tensor([src_tokens], dtype=torch.long).to(device)
        
        # 初始化目标序列（以起始符开始）
        tgt_indices = [bos_idx]
        
        for step in range(max_len):
            # 准备目标序列张量
            tgt_tensor = torch.tensor([tgt_indices], dtype=torch.long).to(device)
            
            # 生成目标掩码
            tgt_mask = model.generate_square_subsequent_mask(tgt_tensor.size(1)).to(device)
            
            # 模型前向传播
            output = model(src_tensor, tgt_tensor, tgt_mask)
            
            # 获取最后一个时间步的预测
            next_token_logits = output[0, -1, :].clone()  # 克隆以避免修改原始张量
            
            # 应用温度参数
            next_token_logits = next_token_logits / temperature
            
            # 应用Top-p (Nucleus) 采样
            if top_p > 0.0:
                # 对logits进行排序
                sorted_logits, sorted_indices = torch.sort(next_token_logits, descending=True)
                cumulative_probs = torch.cumsum(torch.softmax(sorted_logits, dim=-1), dim=-1)
                
                # 创建一个掩码，标记累积概率超过top_p的位置
                sorted_indices_to_remove = cumulative_probs > top_p
                
                # 确保至少保留一个token（即使它的概率很高）
                sorted_indices_to_remove[..., 0] = False
                
                # 将需要移除的token的logits设为负无穷
                indices_to_remove = sorted_indices_to_remove.scatter(0, sorted_indices, sorted_indices_to_remove)
                next_token_logits[indices_to_remove] = -float('Inf')
            
            # 应用softmax获取概率分布
            probs = torch.softmax(next_token_logits, dim=-1)
            
            # 多项式采样
            next_token = torch.multinomial(probs, num_samples=1).item()
            
            # 添加到生成序列
            tgt_indices.append(next_token)
            
            if verbose and step % 5 == 0:
                partial_text = sp_target.decode_ids(tgt_indices[1:])
                print(f"步骤 {step}: 部分生成: {partial_text}")
            
            # 如果遇到结束符则停止
            if next_token == eos_idx:
                if verbose:
                    print(f"在第{step}步遇到结束符")
                break
                
        # 移除起始符和结束符
        if tgt_indices and tgt_indices[0] == bos_idx:
            tgt_indices = tgt_indices[1:]
        if eos_idx in tgt_indices:
            eos_pos = tgt_indices.index(eos_idx)
            tgt_indices = tgt_indices[:eos_pos]
        
        # 使用SentencePiece解码
        generated_text = sp_target.decode_ids(tgt_indices)
        
        if verbose:
            print(f"最终生成IDs: {tgt_indices}")
            print(f"最终生成Tokens: {sp_target.encode_as_pieces(generated_text)}")
            print(f"最终生成文本: {generated_text}")
        
        return generated_text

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
    

# 主函数
def main():
    parser = argparse.ArgumentParser(description='Translate sentences using a trained Transformer model')
    
    # 模型路径参数
    parser.add_argument('--model_path', type=str, default='weights/best_model.pth', help='Path to the trained model file')
    parser.add_argument('--src_sp_model', type=str, default=r"data\train\spm_model_train_src.model", help='Source SentencePiece model path')
    parser.add_argument('--tgt_sp_model', type=str, default=r"data\train\spm_model_train_tgt.model", help='Target SentencePiece model path')
    parser.add_argument('--src_vocab', type=str, default="data/train/spm_model_train_src.vocab", help='Source vocabulary file path')
    parser.add_argument('--tgt_vocab', type=str, default="data/train/spm_model_train_tgt.vocab", help='Target vocabulary file path')
    
       
    # 模型参数
    parser.add_argument('--d_model', type=int, default=512, help='Model dimension')
    parser.add_argument('--nheads', type=int, default=8, help='Number of attention heads')
    parser.add_argument('--num_layers', type=int, default=6, help='Number of encoder/decoder layers')
    parser.add_argument('--dropout', type=float, default=0.1, help='Dropout rate')
    parser.add_argument('--max_len', type=int, default=128, help='Maximum sequence length')
    parser.add_argument('--ffn_dim', type=int, default=2048, help='dim_feedforward')

  
    # 设备参数
    parser.add_argument('--device', type=str, default='auto', 
                        choices=['auto', 'cpu', 'cuda'], 
                        help='Device to use (default: auto)')
    
    args = parser.parse_args()
    
    # 设置设备
    if args.device == 'auto':
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    else:
        device = torch.device(args.device)
    print(f"使用设备: {device}")
    
    
    src_vocab_info = load_spm_vocab_info(args.src_sp_model)
    tgt_vocab_info = load_spm_vocab_info(args.tgt_sp_model)
    print(f"src_vocab_size:{src_vocab_info['vocab_size']}, tgt_vocab_size:{tgt_vocab_info['vocab_size']}")
    
    sp_source = spm.SentencePieceProcessor()
    sp_source.load(args.src_sp_model)  # 源语言模型

    sp_target = spm.SentencePieceProcessor()
    sp_target.load(args.tgt_sp_model)  # 目标语言模型

    model = CoupleTransformerModel(
        src_vocab_size=src_vocab_info['vocab_size'],
        tgt_vocab_size=tgt_vocab_info['vocab_size'],
        embedding_dim=args.d_model,
        num_heads=args.nheads,
        num_layers=args.num_layers,
        ffn_dim=args.ffn_dim,
        dropout=args.dropout,
        pad_idx=src_vocab_info['pad_id']
    ).to(device)
    
    # 加载模型权重
    print(f"从 {args.model_path} 加载模型权重...")
    state_dict = torch.load(args.model_path, map_location=device)
    
    model.load_state_dict(state_dict)
    
    while True:
        try:
            input_sentence = input('请输入上联：')
            
            result = predict_couplet_with_sp(
                model=model,
                src_text=input_sentence,
                sp_source=sp_source,
                sp_target=sp_target,
                bos_idx=src_vocab_info['bos_id'],
                eos_idx=src_vocab_info['eos_id'],
                pad_idx=src_vocab_info['pad_id'],
                device=device
            )
            
            print(f"下联：{result}\n")
        except EOFError:
            break
    
if __name__ == '__main__':
    main()
 