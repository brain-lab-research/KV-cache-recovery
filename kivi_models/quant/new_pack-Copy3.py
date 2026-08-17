import triton
import triton.language as tl
import numpy as np
import torch


def quant_and_pack_kcache(k: torch.FloatTensor, group_size: int, bits: int):
    """
    Старая CPU-реализация квантования k-кэша.
    Оставлена для совместимости/отладки, логика пер-групповая внутри батча.
    Ожидаем k формы: (B, nh, T, D), группировка по T.
    """
    assert len(k.shape) == 4
    shape = k.shape
    B, nh, T, D = shape
    assert T % group_size == 0
    num_groups = T // group_size

    # (B, nh, num_groups, group_size, D)
    new_shape = (B, nh, num_groups, group_size, D)
    data = k.view(new_shape)

    max_int = 2 ** bits - 1
    # min/max по group_size внутри (b, h, group, d)
    mn = torch.min(data, dim=-2, keepdim=True)[0]  # (B, nh, num_groups, 1, D)
    mx = torch.max(data, dim=-2, keepdim=True)[0]  # (B, nh, num_groups, 1, D)

    scale = (mx - mn) / max_int
    scale = torch.where(scale == 0, torch.ones_like(scale), scale)

    data = data - mn
    data.div_(scale)
    data = data.clamp_(0, max_int).round_().to(torch.int32)
    data = data.view(shape)

    code = pack_tensor(data, bits, pack_dim=2)
    # scale, mn: (B, nh, num_groups, D)
    return code, scale.squeeze(-2), mn.squeeze(-2)


def quant_and_pack_vcache(v: torch.FloatTensor, group_size: int, bits: int):
    """
    Старая CPU-реализация квантования v-кэша.
    Квантуем по последнему измерению (фичи), группируясь по group_size.
    Ожидаем v формы: (B, nh, T, D), группировка по D.
    """
    shape = v.shape
    assert len(shape) == 4
    assert v.shape[-1] % group_size == 0

    B, nh, T, D = shape
    num_groups = D // group_size
    # (B, nh, T, num_groups, group_size)
    new_shape = (B, nh, T, num_groups, group_size)
    data = v.view(new_shape)

    max_int = 2 ** bits - 1
    mn = torch.min(data, dim=-1, keepdim=True)[0]  # (B, nh, T, num_groups, 1)
    mx = torch.max(data, dim=-1, keepdim=True)[0]  # (B, nh, T, num_groups, 1)

    scale = (mx - mn) / max_int
    scale = torch.where(scale == 0, torch.ones_like(scale), scale)

    data = data - mn
    data.div_(scale)
    data = data.clamp_(0, max_int).round_().to(torch.int32)
    data = data.view(shape)

    code = pack_tensor(data, bits, pack_dim=3)
    # scale, mn: (B, nh, T, num_groups)
    return code, scale.squeeze(-1), mn.squeeze(-1)


def unpack_and_dequant_kcache(
    k_code: torch.FloatTensor,
    scale: torch.FloatTensor,
    mn: torch.FloatTensor,
    group_size: int,
    bits: int,
):
    pack_dim = 2
    assert bits in [2, 4, 8]
    assert len(k_code.shape) == 4
    data = unpack_tensor(k_code, bits, pack_dim=pack_dim)
    shape = data.shape
    num_groups = shape[pack_dim] // group_size
    data = data.view(
        shape[:pack_dim] + (num_groups, group_size,) + shape[pack_dim + 1 :]
    )
    data = data.to(torch.float16)
    data = data * scale.unsqueeze(-2) + mn.unsqueeze(-2)
    return data.view(shape)


def unpack_and_dequant_vcache(
    v_code: torch.FloatTensor,
    scale: torch.FloatTensor,
    mn: torch.FloatTensor,
    group_size: int,
    bits: int,
):
    assert bits in [2, 4, 8]
    assert len(v_code.shape) == 4
    data = unpack_tensor(v_code, bits, pack_dim=3)
    shape = data.shape
    num_groups = shape[-1] // group_size
    data = data.view(shape[:-1] + (num_groups, group_size))
    data = data.to(torch.float16)
    data = data * scale.unsqueeze(-1) + mn.unsqueeze(-1)
    return data.view(shape)


def pack_tensor(data, bits, pack_dim):
    """
    Простая CPU-упаковка по измерению pack_dim.
    Используется только там, где нет Triton или для отладки.
    data: int32 тензор.
    """
    shape = data.shape
    feat_per_int = 32 // bits
    assert bits in [2, 4, 8], "Only 2, 4, 8 bits are supported"
    assert (
        shape[pack_dim] % feat_per_int == 0
    ), "Dimension length must be divisible by number of features per int"

    code = torch.zeros(
        shape[:pack_dim] + (shape[pack_dim] // feat_per_int,) + shape[pack_dim + 1 :],
        dtype=torch.int32,
        device=data.device,
    )
    i = 0
    row = 0
    unpacked_indices = [slice(None)] * len(data.shape)
    packed_indices = [slice(None)] * len(data.shape)
    while row < code.shape[pack_dim]:
        packed_indices[pack_dim] = row
        for j in range(i, i + (32 // bits)):
            unpacked_indices[pack_dim] = j
            code[packed_indices] |= data[unpacked_indices] << (bits * (j - i))
        i += 32 // bits
        row += 1
    return code


def unpack_tensor(v_code: torch.FloatTensor, bits: int, pack_dim: int):
    assert bits in [2, 4, 8]
    shape = v_code.shape
    feat_per_int = 32 // bits
    new_shape = shape[:pack_dim] + (shape[pack_dim] * feat_per_int,) + shape[pack_dim + 1 :]
    unpacked_v_code = torch.zeros(new_shape, dtype=torch.int8, device=v_code.device)
    i = torch.arange(new_shape[pack_dim], device=v_code.device) // feat_per_int
    j = torch.arange(new_shape[pack_dim], device=v_code.device) % feat_per_int
    num = 0xFF >> (8 - bits)
    packed_indices = [slice(None)] * len(new_shape)
    packed_indices[pack_dim] = i
    if pack_dim == 2:
        unpacked_v_code = (
            (v_code[packed_indices] >> (j * bits)[None, None, :, None]).to(torch.int16)
        ) & num
    elif pack_dim == 3:
        unpacked_v_code = ((v_code[packed_indices] >> (j * bits)).to(torch.int16)) & num
    else:
        raise NotImplementedError
    return unpacked_v_code


def triton_quantize_and_pack_along_last_dim(
    data: torch.Tensor, group_size: int, bit: int
):
    """
    Квантование и упаковка вдоль последнего измерения (T) без зависимости от batch_size.

    Ожидаем data формы: (B, nh, D, T).

    Для каждого (b, head, d, group) считаем min/max только по своей группе длиной group_size
    (T разбивается на num_groups = T // group_size).

    Итог:
      - Квантованные значения имеют ту же форму (B, nh, D, T) до упаковки.
      - scale, mn имеют форму (B, nh, D, num_groups).
      - code имеет форму (B, nh, D, T // feat_per_int), где feat_per_int = 32 // bit.

    Вся логика полностью поэлементная по (b, head, d): изменение batch_size не влияет
    на результат (эквивалентно обработке каждого сэмпла отдельно с batch_size=1).
    """
    assert len(data.shape) == 4, f"Expected 4D tensor, got {data.shape}"
    B, nh, D, T = data.shape

    assert T % group_size == 0, "T must be divisible by group_size"
    num_groups = T // group_size
    max_int = 2 ** bit - 1
    feat_per_int = 32 // bit
    assert bit in [2, 4, 8], "Only 2, 4, 8 bits are supported"
    assert T % feat_per_int == 0, "T must be divisible by 32 // bit"

    # Переструктурируем данные: (B, nh, D, num_groups, group_size)
    data_reshaped = data.view(B, nh, D, num_groups, group_size)

    # min/max строго внутри каждой группы по последней оси (group_size)
    mn = torch.min(data_reshaped, dim=-1, keepdim=True)[0]  # (B, nh, D, num_groups, 1)
    mx = torch.max(data_reshaped, dim=-1, keepdim=True)[0]  # (B, nh, D, num_groups, 1)

    scale = (mx - mn) / max_int
    # защита от нулевой дисперсии
    scale = torch.where(scale == 0, torch.ones_like(scale), scale)

    # Квантование
    q = (data_reshaped - mn) / scale
    q = q.clamp_(0, max_int).round_().to(torch.int32)  # (B, nh, D, num_groups, group_size)

    # Вернём scale и mn к форме (B, nh, D, num_groups)
    scale = scale.squeeze(-1)  # (B, nh, D, num_groups)
    mn = mn.squeeze(-1)        # (B, nh, D, num_groups)

    # Возвращаемся к (B, nh, D, T)
    q = q.view(B, nh, D, T)

    # Упаковка вдоль последнего измерения T в int32 с помощью чистого PyTorch на GPU:
    # q: (B, nh, D, T)
    feat_per_int = 32 // bit
    T_packed = T // feat_per_int

    # (B, nh, D, T_packed, feat_per_int)
    q_grouped = q.view(B, nh, D, T_packed, feat_per_int)

    # Вектор сдвигов: [0, bits, 2*bits, ..., (feat_per_int-1)*bits]
    shifts = (torch.arange(feat_per_int, device=q.device, dtype=torch.int32) * bit)
    shifts = shifts.view(1, 1, 1, 1, feat_per_int)  # для broadcast

    # Сдвиг и "сумма" по позициям внутри int32 – эквивалентно последовательному |=.
    code = (q_grouped << shifts).sum(dim=-1).to(torch.int32)  # (B, nh, D, T_packed)

    return code, scale, mn
