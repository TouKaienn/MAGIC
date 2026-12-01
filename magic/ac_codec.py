"""Arithmetic coding of the feature grids with torchac.

features.b layout (all integers little-endian u32):
    [K] [len_0 .. len_{K-1}] [level_0 bytes] ... [level_{K-1} bytes]
level bytes:
    [n_records = F_l]  then per channel:  [Kmax] [n_chunks]  then per chunk: [len] [torchac stream]
Symbols of a channel are shifted by its max |x_int| (Kmax) into [0, 2*Kmax]; the
CDF of every symbol is evaluated from its own (mu, sigma).  Channels are split
into chunks so one chunk's CDF table stays <= 256 MB (needed for 1000^3 volumes);
the chunks are independent streams and can be decoded in parallel.
"""
from __future__ import annotations
import math
import struct
from typing import List

import torch
import torchac


def _gaussian_cdf(z):
    return 0.5 * (1.0 + torch.erf(z / math.sqrt(2.0)))


def _laplace_cdf(z):
    z = z.clamp(-30.0, 30.0)
    return 0.5 + 0.5 * torch.sign(z) * (1.0 - torch.exp(-z.abs()))


MAX_CDF_BYTES = 256 * 1024 * 1024


def _chunk_size(K: int) -> int:
    return max(1, MAX_CDF_BYTES // ((2 * K + 2) * 4))


def encode_level(x_int: torch.Tensor, mu: torch.Tensor, scale: torch.Tensor,
                 distribution: str = "laplace") -> bytes:
    """x_int, mu, scale: [1, F, R, R, R] -> bytes."""
    G, C = x_int.shape[:2]
    cdf_fn = _laplace_cdf if distribution == "laplace" else _gaussian_cdf
    payload = struct.pack("I", G * C)
    for g in range(G):
        for c in range(C):
            x_gc = x_int[g, c]
            mu_gc = mu[g, c].detach().cpu().reshape(-1)
            sc_gc = scale[g, c].detach().cpu().reshape(-1)
            K = max(1, int(x_gc.abs().max().item()))
            if 2 * K + 1 > 32767:       # torchac: int16 symbols / 16-bit CDF
                raise ValueError(f"symbol range too large (K={K}); rate weight too small?")
            sym = (x_gc + K).to(torch.int16).cpu().reshape(-1)
            N = sym.numel()
            chunk = _chunk_size(K)
            n_chunks = (N + chunk - 1) // chunk
            l_vals = (torch.arange(2 * K + 2, dtype=torch.float32) - K - 0.5).view(1, -1)
            payload += struct.pack("II", K, n_chunks)
            for ci in range(n_chunks):
                lo, hi = ci * chunk, min(N, (ci + 1) * chunk)
                cdf = cdf_fn((l_vals - mu_gc[lo:hi].unsqueeze(-1)) / sc_gc[lo:hi].unsqueeze(-1))
                stream = torchac.encode_float_cdf(cdf.contiguous(), sym[lo:hi],
                                                  needs_normalization=True, check_input_bounds=True)
                payload += struct.pack("I", len(stream)) + stream
    return payload


def decode_level(payload: bytes, mu: torch.Tensor, scale: torch.Tensor,
                 distribution: str = "laplace") -> torch.Tensor:
    """Inverse of `encode_level`; returns float integer symbols [1, F, R, R, R] (cpu)."""
    G, C, D, H, W = mu.shape
    N = D * H * W
    cdf_fn = _laplace_cdf if distribution == "laplace" else _gaussian_cdf
    out = torch.zeros(G * C, N, dtype=torch.float32)
    mu_cpu = mu.view(G * C, N).detach().cpu()
    sc_cpu = scale.view(G * C, N).detach().cpu()
    pos = 0
    n_records = struct.unpack_from("I", payload, pos)[0]; pos += 4
    assert n_records == G * C, f"records {n_records} != {G * C}"
    for idx in range(n_records):
        K, n_chunks = struct.unpack_from("II", payload, pos); pos += 8
        chunk = _chunk_size(K)
        l_vals = (torch.arange(2 * K + 2, dtype=torch.float32) - K - 0.5).view(1, -1)
        for ci in range(n_chunks):
            length = struct.unpack_from("I", payload, pos)[0]; pos += 4
            stream = payload[pos:pos + length]; pos += length
            lo, hi = ci * chunk, min(N, (ci + 1) * chunk)
            cdf = cdf_fn((l_vals - mu_cpu[idx, lo:hi].unsqueeze(-1)) / sc_cpu[idx, lo:hi].unsqueeze(-1))
            sym = torchac.decode_float_cdf(cdf.contiguous(), stream, needs_normalization=True)
            out[idx, lo:hi] = sym.float() - K
    return out.view(G, C, D, H, W)


def encode_multires_level_ac(x_int_list: List[torch.Tensor], entropy_model,
                             output_path: str = None) -> int:
    """Encode all levels coarse -> fine; level l is coded with the prior computed
    from the integer symbols of levels < l.  Returns the file size in bytes."""
    em = entropy_model
    streams = []
    for l, x_l in enumerate(x_int_list):
        mu, sigma = em.level_priors(l, x_int_list, x_l.shape)
        streams.append(encode_level(x_l, mu, sigma, em.distribution))
    payload = struct.pack("I", len(streams)) + b"".join(struct.pack("I", len(b)) for b in streams) + b"".join(streams)
    if output_path is not None:
        with open(output_path, "wb") as f:
            f.write(payload)
    return len(payload)


def decode_multires_level_ac(payload_path: str, entropy_model) -> List[torch.Tensor]:
    """Decode features.b -> list of integer-symbol tensors [1, F_l, R_l, R_l, R_l].

    NOTE: keep the entropy-model parameters with requires_grad=True (the default
    after load_state_dict).  Its priors must be computed bit-identically to the
    encoder; switching the Linear layers to requires_grad=False can select a
    different cuBLAS kernel and desynchronise the arithmetic decoder.  For the
    same reason this runs with autograd enabled, like the encoder.  Encode and
    decode on the same GPU model / software stack."""
    em = entropy_model
    payload = open(payload_path, "rb").read()
    K = struct.unpack_from("I", payload, 0)[0]
    assert K == em.K, f"bitstream has {K} levels, model has {em.K}"
    lens = struct.unpack_from(f"{K}I", payload, 4)
    pos = 4 + 4 * K
    dev = em._device()
    x_int_list = []
    for l in range(K):
        stream = payload[pos:pos + lens[l]]; pos += lens[l]
        R, F_l = em.resolutions[l], em.n_features_per_level[l]
        mu, sigma = em.level_priors(l, x_int_list, (1, F_l, R, R, R))
        x_int_list.append(decode_level(stream, mu, sigma, em.distribution).to(dev))
    return x_int_list
