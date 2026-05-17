"""自定义损失函数集合：格式损失（format loss）与 span/boundary loss 的简单实现。

这些函数都接收模型的 `logits` 与 `labels`（tensor），返回标量损失。
实现为 PyTorch 函数，便于在 Trainer.compute_loss 中合并。
"""
import torch
import torch.nn.functional as F


def token_cross_entropy(logits: torch.Tensor, labels: torch.Tensor, ignore_index=-100):
    # logits: (batch, seq_len, vocab)
    # labels: (batch, seq_len)
    lprobs = F.log_softmax(logits, dim=-1)
    vocab = lprobs.size(-1)
    labels_flat = labels.view(-1)
    lprobs_flat = lprobs.view(-1, vocab)
    mask = labels_flat != ignore_index
    if mask.sum() == 0:
        return torch.tensor(0.0, device=logits.device, requires_grad=True)
    selected = lprobs_flat[mask]
    targets = labels_flat[mask]
    loss = F.nll_loss(selected, targets, reduction='mean')
    return loss


def format_loss(logits: torch.Tensor, labels: torch.Tensor, tokenizer, format_tokens: list, ignore_index=-100):
    """
    一个轻量的格式损失实现：对目标中的“格式性”token（例如分隔符、标签词等）给予额外监督。
    - `format_tokens` 应为 tokenizer 中对应格式词的字符串列表（如 '[END]' 或 '|' 等），
      脚本会把它们转换为 token id 集并在 compute 中放大这部分的交叉熵。
    """
    # 将 format token 文本转为 ids
    format_ids = set()
    for t in format_tokens:
        ids = tokenizer.encode(t, add_special_tokens=False)
        format_ids.update(ids)

    # 计算 token CE，但对 format_ids 提高权重
    vocab = logits.size(-1)
    lprobs = F.log_softmax(logits, dim=-1)
    lprobs_flat = lprobs.view(-1, vocab)
    labels_flat = labels.view(-1)
    mask = labels_flat != ignore_index
    if mask.sum() == 0:
        return torch.tensor(0.0, device=logits.device, requires_grad=True)
    selected = lprobs_flat[mask]
    targets = labels_flat[mask]
    base_loss = F.nll_loss(selected, targets, reduction='none')

    # 若目标 token 在 format_ids 中，则乘以 factor
    is_format = torch.tensor([1.5 if int(t.item()) in format_ids else 1.0 for t in targets], device=logits.device)
    loss = (base_loss * is_format).mean()
    return loss


def span_loss(pred_spans: torch.Tensor, gold_spans: torch.Tensor):
    """边界监督的简单实现：使用二元交叉熵判断每个位置是否为边界。
    pred_spans & gold_spans: (batch, seq_len) 的概率/0-1 张量。
    """
    pred = pred_spans.view(-1)
    gold = gold_spans.view(-1).float()
    loss = F.binary_cross_entropy(pred, gold)
    return loss
