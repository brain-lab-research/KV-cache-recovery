import torch
import triton
import triton.language as tl


@triton.jit
def _qbmm_headwise_kernel(
    A_ptr,          # float16, [B, n_heads, M, K]
    B_ptr,          # int32,   [B, n_kv_heads, K, N_packed]
    C_ptr,          # float16, [B, n_heads, M, N]
    scales_ptr,     # float16, [B, n_kv_heads, K, G]
    zeros_ptr,      # float16, [B, n_kv_heads, K, G]
    Bsz,            # int
    n_heads,        # int
    n_kv_heads,     # int
    M,              # int
    N,              # int (распакованный)
    K,              # int
    stride_q_b, stride_q_h, stride_q_m, stride_q_k,
    stride_k_b, stride_k_h, stride_k_k, stride_k_np,
    stride_c_b, stride_c_h, stride_c_m, stride_c_n,
    stride_sc_b, stride_sc_h, stride_sc_k, stride_sc_g,
    stride_ze_b, stride_ze_h, stride_ze_k, stride_ze_g,
    group_size,     # int, группировка по N
    head_group_size,  # int, n_heads // n_kv_heads
    bits: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    """
    Одна программа считает одну строку C[b, h_q, m, :] (вектор длиной N)
    для фиксированных (b, h_q, m). Номер строки задаётся pid_row.

    B-голова для ключей/значений определяется как:
        h_kv = h_q // head_group_size
    что эквивалентно repeat_kv по головам.
    """
    feat_per_int = 32 // bits
    pid_row = tl.program_id(axis=0)  # индекс строки по (B * n_heads * M)
    pid_n = tl.program_id(axis=1)    # блок по N

    # Восстанавливаем (b, h_q, m) из pid_row
    tmp = pid_row // M
    m_idx = pid_row % M
    b_idx = tmp // n_heads
    h_q = tmp % n_heads

    # Если выходим за реальные размеры батча/голов — просто выходим
    # (страховка, если grid чуть больше нужного).
    if b_idx >= Bsz:
        return

    # Находим соответствующую kv‑голову
    h_kv = h_q // head_group_size

    # смещения по N
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    n_mask = offs_n < N

    # индексы по упакованному измерению и сдвиг битов
    offs_np = offs_n // feat_per_int
    shifter = (offs_n % feat_per_int) * bits

    # индекс группы по N для scale/zero
    g_idx = offs_n // group_size

    # маска для извлечения bits-битового значения
    int_mask = (1 << bits) - 1

    # базовые указатели на текущие (b, h_q, m) и (b, h_kv)
    A_row_base = (
        A_ptr
        + b_idx * stride_q_b
        + h_q * stride_q_h
        + m_idx * stride_q_m
    )

    B_base = (
        B_ptr
        + b_idx * stride_k_b
        + h_kv * stride_k_h
    )

    SC_base = (
        scales_ptr
        + b_idx * stride_sc_b
        + h_kv * stride_sc_h
    )

    ZE_base = (
        zeros_ptr
        + b_idx * stride_ze_b
        + h_kv * stride_ze_h
    )

    C_row_base = (
        C_ptr
        + b_idx * stride_c_b
        + h_q * stride_c_h
        + m_idx * stride_c_m
    )

    # Аккумулятор по N
    acc = tl.zeros((BLOCK_N,), dtype=tl.float32)

    # Проходим по K блоками
    for k_start in range(0, K, BLOCK_K):
        offs_k = k_start + tl.arange(0, BLOCK_K)
        k_mask = offs_k < K

        # Загрузка A[b, h_q, m, k]
        a_ptrs = A_row_base + offs_k * stride_q_k
        a = tl.load(a_ptrs, mask=k_mask, other=0.0)  # (BLOCK_K,)

        # Загрузка упакованного B[b, h_kv, k, n_packed]
        b_ptrs = (
            B_base
            + offs_k[:, None] * stride_k_k
            + offs_np[None, :] * stride_k_np
        )
        b_int = tl.load(
            b_ptrs,
            mask=k_mask[:, None] & n_mask[None, :],
            other=0,
        ).to(tl.int32)  # (BLOCK_K, BLOCK_N)

        # Загрузка scale и zero: [K, G], g_idx = n // group_size
        sc_ptrs = (
            SC_base
            + offs_k[:, None] * stride_sc_k
            + g_idx[None, :] * stride_sc_g
        )
        ze_ptrs = (
            ZE_base
            + offs_k[:, None] * stride_ze_k
            + g_idx[None, :] * stride_ze_g
        )
        scales = tl.load(
            sc_ptrs,
            mask=k_mask[:, None] & n_mask[None, :],
            other=0.0,
        )
        zeros = tl.load(
            ze_ptrs,
            mask=k_mask[:, None] & n_mask[None, :],
            other=0.0,
        )

        # Распаковка bits-битовых значений
        b_vals = (b_int >> shifter[None, :]) & int_mask  # (BLOCK_K, BLOCK_N)
        b_vals = b_vals.to(tl.float32) * scales + zeros

        # a: (BLOCK_K,), b_vals: (BLOCK_K, BLOCK_N)
        acc += tl.sum(a[:, None].to(tl.float32) * b_vals, axis=0)

    # Записываем результат
    c_ptrs = C_row_base + offs_n * stride_c_n
    tl.store(c_ptrs, acc.to(tl.float16), mask=n_mask)


def cuda_bmm_fA_qB_outer(
    group_size: int,
    fA: torch.FloatTensor,
    qB: torch.IntTensor,
    scales: torch.FloatTensor,
    zeros: torch.FloatTensor,
    bits: int,
) -> torch.FloatTensor:
    """
    Вычисляет C = fA @ dequant(qB) для квантованных K/V.

    fA : [B, n_heads, M, K] (float16)
    qB : [B, n_kv_heads, K, N_packed] (int32)
    scales, zeros : [B, n_kv_heads, K, G] (float16)
        G = N // group_size, где N = N_packed * (32 // bits).

    Возвращает:
        C : [B, n_heads, M, N] (float16)

    Внутри:
      - каждая строка (b, h_q, m) обрабатывается независимо;
      - для каждой query‑головы h_q выбирается kv‑голова
        h_kv = h_q // (n_heads // n_kv_heads),
        что эквивалентно repeat_kv.
    """
    assert fA.is_cuda and qB.is_cuda and scales.is_cuda and zeros.is_cuda, \
        "Все тензоры должны быть на CUDA"

    assert bits in (2, 4), "Поддерживаются только 2 и 4 бита"

    B, n_heads, M, K = fA.shape
    B2, n_kv_heads, K2, N_packed = qB.shape
    assert B == B2 and K == K2, "Несогласованные размеры fA и qB"

    feat_per_int = 32 // bits
    N = N_packed * feat_per_int

    # Проверки формы scale/zero
    assert scales.shape == (B, n_kv_heads, K, scales.shape[-1])
    assert zeros.shape == (B, n_kv_heads, K, zeros.shape[-1])
    G = scales.shape[-1]
    assert N % group_size == 0, "N должно делиться на group_size"
    assert N // group_size == G, (
        f"Ожидалось G = N // group_size, но G={G}, N={N}, group_size={group_size}"
    )

    assert n_heads % n_kv_heads == 0, "n_heads должно делиться на n_kv_heads"
    head_group_size = n_heads // n_kv_heads

    # Делаем всё непрерывным в памяти
    fA = fA.contiguous()
    qB = qB.contiguous()
    scales = scales.contiguous()
    zeros = zeros.contiguous()

    # Выход
    C = torch.empty((B, n_heads, M, N), device=fA.device, dtype=torch.float16)

    # Общее число строк по (B, n_heads, M)
    total_rows = B * n_heads * M

    # Подбираем размеры блоков
    if N >= 256:
        BLOCK_N = 128
    elif N >= 64:
        BLOCK_N = 64
    else:
        BLOCK_N = 32

    # K обычно 64/128; BLOCK_K=64 хорошо подходит, при меньшем K маскируем хвост.
    BLOCK_K = 64

    grid = lambda META: (
        total_rows,
        triton.cdiv(N, META["BLOCK_N"]),
    )

    _qbmm_headwise_kernel[grid](
        fA, qB, C,
        scales, zeros,
        B, n_heads, n_kv_heads,
        M, N, K,
        fA.stride(0), fA.stride(1), fA.stride(2), fA.stride(3),
        qB.stride(0), qB.stride(1), qB.stride(2), qB.stride(3),
        C.stride(0), C.stride(1), C.stride(2), C.stride(3),
        scales.stride(0), scales.stride(1), scales.stride(2), scales.stride(3),
        zeros.stride(0), zeros.stride(1), zeros.stride(2), zeros.stride(3),
        group_size,
        head_group_size,
        bits=bits,
        BLOCK_N=BLOCK_N,
        BLOCK_K=BLOCK_K,
        num_warps=4,
        num_stages=2,
    )

    return C
