import os
import sentencepiece as spm
import argparse

def train_sentencepiece_model(
    input_file,
    output_dir=".",
    model_prefix="spm_model",
    vocab_size=32000,
    model_type="bpe",
    character_coverage=0.9995,
    pad_id=0,
    unk_id=1,
    bos_id=2,
    eos_id=3,
    pad_piece="<pad>",
    unk_piece="<unk>",
    bos_piece="<s>",
    eos_piece="</s>",
    user_defined_symbols=None,
    split_digits=False,
    hard_vocab_limit=False,
    input_sentence_size=0,
    shuffle_input_sentence=False,
    **kwargs
):
    """
    训练 SentencePiece 模型并生成词表
    
    参数:
    input_file (str): 输入文本文件路径
    output_dir (str): 输出目录
    model_prefix (str): 模型文件前缀
    vocab_size (int): 词表大小
    model_type (str): 模型类型 (bpe, unigram, char, word)
    character_coverage (float): 字符覆盖率
    pad_id, unk_id, bos_id, eos_id: 特殊 token 的 ID
    pad_piece, unk_piece, bos_piece, eos_piece: 特殊 token 的字符串表示
    user_defined_symbols (list): 自定义符号列表
    split_digits (bool): 是否拆分数字 (英文推荐 True)
    hard_vocab_limit (bool): 是否严格限制词表大小
    input_sentence_size (int): 使用的句子数量 (0表示全部)
    shuffle_input_sentence (bool): 是否打乱句子顺序
    kwargs: 其他 SentencePiece 参数
    """
    
    # 确保输出目录存在
    os.makedirs(output_dir, exist_ok=True)
    
    # 构建输出路径
    model_path = os.path.join(output_dir, model_prefix)
    
    # 准备参数
    params = {
        "input": input_file,
        "model_prefix": model_path,
        "vocab_size": vocab_size,
        "model_type": model_type,
        "character_coverage": character_coverage,
        "pad_id": pad_id,
        "unk_id": unk_id,
        "bos_id": bos_id,
        "eos_id": eos_id,
        "pad_piece": pad_piece,
        "unk_piece": unk_piece,
        "bos_piece": bos_piece,
        "eos_piece": eos_piece,
        "hard_vocab_limit": str(hard_vocab_limit).lower(),
        "input_sentence_size": input_sentence_size,
        "shuffle_input_sentence": str(shuffle_input_sentence).lower(),
        **kwargs
    }
    
    # 添加可选参数
    if user_defined_symbols:
        params["user_defined_symbols"] = ",".join(user_defined_symbols)
    
    if split_digits:
        params["split_digits"] = "true"
    
    # 构建参数字符串
    arg_str = " ".join([f"--{k}={v}" for k, v in params.items()])
    
    # 训练模型
    spm.SentencePieceTrainer.train(arg_str)
    
    print(f"\n模型训练完成！文件保存在:")
    print(f"- 模型文件: {model_path}.model")
    print(f"- 词表文件: {model_path}.vocab")
    
    # 检查文件是否存在
    model_file = f"{model_path}.model"
    vocab_file = f"{model_path}.vocab"
    print(f"模型文件存在: {os.path.exists(model_file)}")
    print(f"词表文件存在: {os.path.exists(vocab_file)}")
    
    return model_file, vocab_file

def load_and_test_model(model_file):
    """加载模型并进行简单测试"""
    sp = spm.SentencePieceProcessor()
    sp.load(model_file)
    
    # 根据语言选择测试文本
    test_text_zh = "自然语言处理是人工智能的重要分支。"
    test_text_en = "Natural language processing is a key branch of artificial intelligence."
    
    # 尝试自动检测语言（简单启发式）
    if any('\u4e00' <= char <= '\u9fff' for char in test_text_zh):
        test_text = test_text_zh
        lang = "中文"
    else:
        test_text = test_text_en
        lang = "英文"
    
    print(f"\n{'='*50}")
    print(f"模型测试 ({lang})")
    print(f"{'='*50}")
    print(f"测试文本: {test_text}")
    
    # 编码为 token
    tokens = sp.encode_as_pieces(test_text)
    print("\n分词结果:")
    print(tokens)
    
    # 编码为 ID
    ids = sp.encode_as_ids(test_text)
    print("\nToken IDs:")
    print(ids)
    
    # 解码回文本
    decoded = sp.decode_pieces(tokens)
    print("\n解码结果:")
    print(decoded)
    
    # 打印词表信息
    print(f"\n词表信息:")
    print(f"- 词汇量: {sp.get_piece_size()}")
    print(f"- <unk> ID: {sp.unk_id()} ({sp.id_to_piece(sp.unk_id())})")
    print(f"- <pad> ID: {sp.pad_id()} ({sp.id_to_piece(sp.pad_id())})")
    print(f"- <s> ID: {sp.bos_id()} ({sp.id_to_piece(sp.bos_id())})")
    print(f"- </s> ID: {sp.eos_id()} ({sp.id_to_piece(sp.eos_id())})")
    
    return sp

def print_vocab_sample(vocab_file, num_lines=20):
    """打印词表示例"""
    print(f"\n{'='*50}")
    print(f"词表示例 (前{num_lines}行)")
    print(f"{'='*50}")
    try:
        with open(vocab_file, "r", encoding="utf-8") as f:
            for i, line in enumerate(f):
                if i < num_lines:
                    print(line.strip())
                else:
                    break
    except Exception as e:
        print(f"读取词表文件出错: {e}")

def main():
    # 解析命令行参数
    parser = argparse.ArgumentParser(description="使用SentencePiece训练词表")
    parser.add_argument("--input", type=str, default="data/train/in.txt", help="输入文本文件路径")
    parser.add_argument("--output_dir", type=str, default="data/train", help="输出目录")
    parser.add_argument("--prefix", type=str, default="spm_model_train_srg", help="模型文件前缀")
    parser.add_argument("--lang", type=str, choices='zh', default="zh", help="语言类型")
    parser.add_argument("--vocab_size", type=int, default=32000, help="词表大小")
    parser.add_argument("--model_type", type=str, default="unigram", help="模型类型")
    args = parser.parse_args()
    
    # 根据语言设置默认配置
    if args.lang == "zh":
        # 中文配置
        config = {
            "input_file": args.input,
            "output_dir": args.output_dir,
            "model_prefix": args.prefix or "zh_spm",
            "vocab_size": args.vocab_size or 16000,
            "model_type": args.model_type or "unigram",
            "character_coverage": 0.9995,
            "user_defined_symbols": ["[CLS]", "[SEP]", "[MASK]", "[PAD]"],
            "split_digits": False,
            "pad_piece": "<pad>",
            "unk_piece": "<unk>",
            "bos_piece": "<s>",
            "eos_piece": "</s>"
        }
        print("使用中文配置")
    else:  # en
        # 英文配置
        config = {
            "input_file": args.input,
            "output_dir": args.output_dir,
            "model_prefix": args.prefix or "en_spm",
            "vocab_size": args.vocab_size or 32000,
            "model_type": args.model_type or "bpe",
            "character_coverage": 1.0,
            "user_defined_symbols": ["[CLS]", "[SEP]", "[MASK]", "[PAD]"],
            "split_digits": True,
            "pad_piece": "<pad>",
            "unk_piece": "<unk>",
            "bos_piece": "<s>",
            "eos_piece": "</s>"
        }
        print("使用英文配置")
    
    # 训练模型
    model_file, vocab_file = train_sentencepiece_model(**config)
    
    # 测试模型
    sp = load_and_test_model(model_file)
    
    # 打印词表示例
    print_vocab_sample(vocab_file)
    
    # 保存配置信息
    config_file = os.path.join(args.output_dir, f"{config['model_prefix']}_config.txt")
    with open(config_file, "w", encoding="utf-8") as f:
        f.write("SentencePiece 训练配置:\n")
        for k, v in config.items():
            f.write(f"{k}: {v}\n")
        f.write(f"\n模型文件: {model_file}\n")
        f.write(f"词表文件: {vocab_file}\n")
    
    print(f"\n配置已保存到: {config_file}")

if __name__ == "__main__":
    
    # main()
    load_and_test_model(r'data\train\spm_model_train_srg.model')